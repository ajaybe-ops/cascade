import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { guardrailsFromConfig, loadConfig, type GuardrailConfig } from "../config.js";
import { decidePolicy } from "../policy.js";
import type { CascadeSummary } from "../decision-engine/cascade.js";
import type { Answer, QuestionMap } from "../decision-engine/contracts.js";
import { LayaClient, type LayaProtocol } from "../decision-engine/laya-client.js";
import { MockDecisionModel } from "../decision-engine/mock-model.js";
import { normalizedEntropy } from "../decision-engine/uncertainty.js";
import type { WorldState } from "../world-model/schema.js";
import { readJsonl, groupRecords } from "./io.js";
import {
  actionConsistency,
  binaryEce,
  choiceAccuracy,
  formatMetric,
  scoreMae,
  type ActionPair,
  type ChoicePair,
  type NoulPair,
  type ScorePair,
} from "./metrics.js";
import type { TrainingLevel, TrainingRecord } from "./schema.js";

/**
 * Compare the mock decision engine with a fine-tuned Laya adapter on the
 * validation split.
 *
 * Both engines answer the exact typed questions recorded in the JSONL, so the
 * comparison is level-for-level and does not depend on either engine's coarse
 * answers steering the next level's question text. The deterministic policy
 * layer is then run on each engine's reconstructed cascade summary, which is
 * what makes "policy-action consistency" meaningful: it measures whether the
 * two engines would cause Cascade to execute the same action.
 */

const LEVEL_ORDER: TrainingLevel[] = ["sketch", "refine", "act"];
const SEVERITY_LABELS = ["Low", "Medium", "High", "Critical"] as const;

interface ModelMetrics {
  choiceAccuracy: number;
  scoreMae: number;
  noulEce: number;
  policyAccuracy: number;
  choiceCount: number;
  scoreCount: number;
  noulCount: number;
  policyCount: number;
}

interface EvaluationResult {
  states: number;
  records: number;
  mock: ModelMetrics;
  laya?: ModelMetrics;
  policyConsistency?: number;
  policyConsistencyCount: number;
  layaStatus: string;
  markdown: string;
}

interface Collectors {
  choice: ChoicePair[];
  score: ScorePair[];
  noul: NoulPair[];
  policyVsGold: ActionPair[];
}

function emptyCollectors(): Collectors {
  return { choice: [], score: [], noul: [], policyVsGold: [] };
}

function answerMap(
  answers: unknown,
): Record<string, Answer> {
  return answers as Record<string, Answer>;
}

function collectRecordMetrics(
  records: readonly TrainingRecord[],
  predictions: Map<TrainingLevel, Record<string, Answer>>,
  collectors: Collectors,
): void {
  for (const record of records) {
    const predicted = predictions.get(record.level);
    if (!predicted) continue;

    for (const [id, question] of Object.entries(record.questions)) {
      const expected = record.expected[id];
      const answer = predicted[id];
      if (expected === undefined || !answer) continue;

      if (question.type === "choice" && answer.type === "choice" && typeof expected === "string") {
        collectors.choice.push({ expected, predicted: answer.choice });
      } else if (
        question.type === "score" &&
        answer.type === "score" &&
        typeof expected === "number"
      ) {
        collectors.score.push({ expected, predicted: answer.score });
      } else if (
        question.type === "noul" &&
        answer.type === "noul" &&
        typeof expected === "boolean"
      ) {
        collectors.noul.push({ expected, probability: answer.noul });
      }
    }
  }
}

function modelMetrics(
  collectors: Collectors,
  policyPairs: readonly ActionPair[],
): ModelMetrics {
  return {
    choiceAccuracy: choiceAccuracy(collectors.choice),
    scoreMae: scoreMae(collectors.score),
    noulEce: binaryEce(collectors.noul).ece,
    policyAccuracy: actionConsistency(policyPairs),
    choiceCount: collectors.choice.length,
    scoreCount: collectors.score.length,
    noulCount: collectors.noul.length,
    policyCount: policyPairs.length,
  };
}

function summaryFromPredictions(
  state: WorldState,
  predictions: Map<TrainingLevel, { questions: QuestionMap; answers: Record<string, Answer> }>,
): CascadeSummary | null {
  const sketch = predictions.get("sketch");
  const refine = predictions.get("refine");
  const act = predictions.get("act");
  if (!sketch || !refine || !act) return null;

  const situation = sketch.answers.situation;
  const posture = sketch.answers.posture;
  const customerRisk = sketch.answers.customer_risk;
  const severity = refine.answers.severity_level;
  const needsHuman = refine.answers.needs_human;
  const nextAction = act.answers.next_action;
  const safety = act.answers.safe_to_auto_remediate;

  if (
    situation?.type !== "choice" ||
    posture?.type !== "choice" ||
    customerRisk?.type !== "noul" ||
    severity?.type !== "score" ||
    needsHuman?.type !== "noul" ||
    nextAction?.type !== "choice" ||
    safety?.type !== "noul"
  ) {
    return null;
  }

  const severityLevelCount =
    refine.questions.severity_level?.type === "score"
      ? refine.questions.severity_level.criteria.length
      : 4;
  const severityIndex = Math.round(severity.score);
  const postureEntropy = normalizedEntropy(posture.probabilities);
  const actionEntropy = normalizedEntropy(nextAction.probabilities);

  return {
    situation: situation.choice,
    posture: posture.choice,
    customerRisk: customerRisk.noul,
    severityScore: severity.score,
    severityNormalized: severity.score / Math.max(1, severityLevelCount - 1),
    severityLabel:
      severity.legend[String(severityIndex)] ??
      SEVERITY_LABELS[severityIndex] ??
      "Unknown",
    severityLevelCount,
    needsHuman: needsHuman.noul,
    nextAction: nextAction.choice,
    actionConfidence: nextAction.confidence,
    safetyProbability: safety.noul,
    postureEntropy,
    actionEntropy,
    uncertaintyReduction: postureEntropy - actionEntropy,
    calls: 3,
    questionCount: 7,
    totalElapsedMs: 0,
    wallClockMs: 0,
    usage: { inputTokens: 0, outputTokens: 0 },
  };
}

function summaryFromGold(
  records: readonly TrainingRecord[],
): CascadeSummary | null {
  const byLevel = new Map(records.map((record) => [record.level, record]));
  const sketch = byLevel.get("sketch")?.expected;
  const refine = byLevel.get("refine")?.expected;
  const act = byLevel.get("act")?.expected;
  if (!sketch || !refine || !act) return null;

  const situation = sketch.situation;
  const posture = sketch.posture;
  const customerRisk = sketch.customer_risk;
  const severity = refine.severity_level;
  const needsHuman = refine.needs_human;
  const nextAction = act.next_action;
  const safety = act.safe_to_auto_remediate;

  if (
    typeof situation !== "string" ||
    typeof posture !== "string" ||
    typeof customerRisk !== "boolean" ||
    typeof severity !== "number" ||
    typeof needsHuman !== "boolean" ||
    typeof nextAction !== "string" ||
    typeof safety !== "boolean"
  ) {
    return null;
  }

  const severityIndex = Math.min(
    SEVERITY_LABELS.length - 1,
    Math.max(0, Math.round(severity)),
  );

  return {
    situation,
    posture,
    customerRisk: customerRisk ? 1 : 0,
    severityScore: severity,
    severityNormalized: severity / 3,
    severityLabel: SEVERITY_LABELS[severityIndex] ?? "Unknown",
    severityLevelCount: 4,
    needsHuman: needsHuman ? 1 : 0,
    nextAction,
    actionConfidence: 1,
    safetyProbability: safety ? 1 : 0,
    postureEntropy: 0,
    actionEntropy: 0,
    uncertaintyReduction: 0,
    calls: 3,
    questionCount: 7,
    totalElapsedMs: 0,
    wallClockMs: 0,
    usage: { inputTokens: 0, outputTokens: 0 },
  };
}

function policyAction(
  summary: CascadeSummary | null,
  state: WorldState,
  guardrails: GuardrailConfig,
): string | null {
  if (!summary) return null;
  return decidePolicy({
    state,
    summary,
    guardrails,
    currentTick: 1,
    lastExecutedTick: () => null,
  }).action;
}

function ordered(records: readonly TrainingRecord[]): TrainingRecord[] {
  return [...records].sort(
    (left, right) =>
      LEVEL_ORDER.indexOf(left.level) - LEVEL_ORDER.indexOf(right.level),
  );
}

export interface EvaluateOptions {
  dataPath?: string;
  adapterPath?: string;
  baseUrl?: string;
  protocol?: LayaProtocol;
  model?: string;
  limit?: number;
  mockOnly?: boolean;
  requireLaya?: boolean;
  outputPath?: string;
  timeoutMs?: number;
}

export async function evaluateAdapter(
  options: EvaluateOptions = {},
): Promise<EvaluationResult> {
  const config = loadConfig({});
  const dataPath = path.resolve(
    options.dataPath ?? path.join(config.FINETUNE_DATA_DIR, "cascade-val.jsonl"),
  );
  const records = readJsonl(dataPath);
  const groups = [...groupRecords(records).values()];
  const limited = options.limit && options.limit > 0 ? groups.slice(0, options.limit) : groups;

  const mockCollectors = emptyCollectors();
  const layaCollectors = emptyCollectors();
  const consistencyPairs: ActionPair[] = [];
  const guardrails = guardrailsFromConfig(config);

  let laya: LayaClient | undefined;
  let layaStatus = "disabled (--mock-only)";
  const adapterPath = path.resolve(
    options.adapterPath ?? config.LAYA_ADAPTER_PATH,
  );

  if (!options.mockOnly) {
    if (!fs.existsSync(adapterPath)) {
      layaStatus = `adapter not found at ${adapterPath}`;
    } else {
      laya = new LayaClient({
        baseUrl: options.baseUrl ?? config.LAYA_BASE_URL,
        model: options.model ?? config.DECISION_MODEL,
        protocol: options.protocol ?? config.LAYA_PROTOCOL,
        ...(config.LAYA_API_KEY ? { apiKey: config.LAYA_API_KEY } : {}),
        timeoutMs: options.timeoutMs ?? config.LAYA_TIMEOUT_MS,
      });
      layaStatus = `connected to ${options.baseUrl ?? config.LAYA_BASE_URL}`;
    }
  }

  let states = 0;
  let recordCount = 0;
  let layaError: string | undefined;

  for (const group of limited) {
    const state = group[0]?.state;
    if (!state) continue;

    const levels = ordered(group);
    recordCount += levels.length;

    const mockPredictions = new Map<
      TrainingLevel,
      { questions: QuestionMap; answers: Record<string, Answer> }
    >();
    const layaPredictions = new Map<
      TrainingLevel,
      { questions: QuestionMap; answers: Record<string, Answer> }
    >();

    // Pin the mock to the state timestamp so deploy-age signals match export.
    const stateMock = new MockDecisionModel({
      now: () => new Date(state.updatedAt),
    });

    for (const record of levels) {
      mockPredictions.set(record.level, {
        questions: record.questions,
        answers: answerMap(stateMock.answer(state, record.questions)),
      });
    }
    collectRecordMetrics(
      levels,
      new Map(
        [...mockPredictions].map(([level, value]) => [level, value.answers]),
      ),
      mockCollectors,
    );

    if (laya && !layaError) {
      try {
        for (const record of levels) {
          const result = await laya.decide(state, record.questions);
          layaPredictions.set(record.level, {
            questions: record.questions,
            answers: answerMap(result.answers),
          });
        }
        collectRecordMetrics(
          levels,
          new Map(
            [...layaPredictions].map(([level, value]) => [level, value.answers]),
          ),
          layaCollectors,
        );
      } catch (error) {
        layaError = error instanceof Error ? error.message : String(error);
        layaStatus = `unavailable (${layaError})`;
        layaPredictions.clear();
        layaCollectors.choice.length = 0;
        layaCollectors.score.length = 0;
        layaCollectors.noul.length = 0;
        layaCollectors.policyVsGold.length = 0;
        consistencyPairs.length = 0;
      }
    }

    const mockSummary = summaryFromPredictions(state, mockPredictions);
    const mockAction = policyAction(mockSummary, state, guardrails);
    const goldSummary = summaryFromGold(levels);
    const goldAction = policyAction(goldSummary, state, guardrails);

    if (mockAction && goldAction) {
      mockCollectors.policyVsGold.push({
        reference: goldAction,
        predicted: mockAction,
      });
    }

    if (
      laya &&
      !layaError &&
      levels.every((record) => layaPredictions.has(record.level))
    ) {
      const layaSummary = summaryFromPredictions(state, layaPredictions);
      const layaAction = policyAction(layaSummary, state, guardrails);
      if (layaAction && goldAction) {
        layaCollectors.policyVsGold.push({
          reference: goldAction,
          predicted: layaAction,
        });
      }
      if (layaAction && mockAction) {
        consistencyPairs.push({
          reference: mockAction,
          predicted: layaAction,
        });
      }
    }

    states += 1;
  }

  if (options.requireLaya && (!laya || layaError)) {
    throw new Error(
      `Laya is required but unavailable: ${layaError ?? layaStatus}`,
    );
  }

  const mock = modelMetrics(mockCollectors, mockCollectors.policyVsGold);
  const layaMetrics =
    laya && !layaError
      ? modelMetrics(layaCollectors, layaCollectors.policyVsGold)
      : undefined;
  const policyConsistency =
    consistencyPairs.length > 0
      ? actionConsistency(consistencyPairs)
      : undefined;

  const markdown = renderMarkdown({
    dataPath,
    states,
    records: recordCount,
    mock,
    ...(layaMetrics ? { laya: layaMetrics } : {}),
    ...(policyConsistency !== undefined ? { policyConsistency } : {}),
    policyConsistencyCount: consistencyPairs.length,
    layaStatus,
    ...(layaError ? { layaError } : {}),
  });

  const outputPath = path.resolve(
    options.outputPath ?? path.join(config.FINETUNE_OUTPUT_DIR, "evaluation.md"),
  );
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, `${markdown}\n`, "utf8");

  return {
    states,
    records: recordCount,
    mock,
    ...(layaMetrics ? { laya: layaMetrics } : {}),
    ...(policyConsistency !== undefined ? { policyConsistency } : {}),
    policyConsistencyCount: consistencyPairs.length,
    layaStatus,
    markdown,
  };
}

function delta(laya: number | undefined, mock: number, lowerIsBetter = false): string {
  if (laya === undefined) return "—";
  const difference = laya - mock;
  const sign = difference > 0 ? "+" : "";
  const value = `${sign}${formatMetric(difference, 3)}`;
  if (Math.abs(difference) < 0.0005) return value;
  const better = lowerIsBetter ? difference < 0 : difference > 0;
  return `${value} ${better ? "✅" : "⚠️"}`;
}

function renderMarkdown(input: {
  dataPath: string;
  states: number;
  records: number;
  mock: ModelMetrics;
  laya?: ModelMetrics;
  policyConsistency?: number;
  policyConsistencyCount: number;
  layaStatus: string;
  layaError?: string;
}): string {
  const { mock, laya } = input;
  const rows = [
    [
      "Choice accuracy (↑)",
      formatMetric(mock.choiceAccuracy),
      laya ? formatMetric(laya.choiceAccuracy) : "—",
      delta(laya?.choiceAccuracy, mock.choiceAccuracy),
    ],
    [
      "Score MAE (↓)",
      formatMetric(mock.scoreMae),
      laya ? formatMetric(laya.scoreMae) : "—",
      delta(laya?.scoreMae, mock.scoreMae, true),
    ],
    [
      "noul ECE (↓)",
      formatMetric(mock.noulEce),
      laya ? formatMetric(laya.noulEce) : "—",
      delta(laya?.noulEce, mock.noulEce, true),
    ],
    [
      "Policy-action accuracy vs labels (↑)",
      formatMetric(mock.policyAccuracy),
      laya ? formatMetric(laya.policyAccuracy) : "—",
      delta(laya?.policyAccuracy, mock.policyAccuracy),
    ],
  ];

  const consistency =
    input.policyConsistency !== undefined
      ? formatMetric(input.policyConsistency)
      : "—";

  return [
    "# Cascade adapter evaluation",
    "",
    `- Dataset: \`${input.dataPath}\``,
    `- Validation states: **${input.states}** (${input.records} level records)`,
    `- Mock questions: ${mock.choiceCount} choice, ${mock.scoreCount} score, ${mock.noulCount} noul`,
    laya
      ? `- Laya questions: ${laya.choiceCount} choice, ${laya.scoreCount} score, ${laya.noulCount} noul`
      : null,
    `- Laya status: ${input.layaStatus}`,
    input.layaError ? `- Laya error: \`${input.layaError}\`` : null,
    "",
    "| Metric | Mock | Laya (fine-tuned) | Δ (Laya − Mock) |",
    "|---|---:|---:|---:|",
    ...rows.map((row) => `| ${row.join(" | ")} |`),
    `| Policy-action agreement with mock (↑) | 1.000 | ${consistency} | ${
      input.policyConsistency !== undefined
        ? delta(input.policyConsistency, 1)
        : "—"
    } |`,
    "",
    laya
      ? `Policy-action agreement is measured over ${input.policyConsistencyCount} states where both engines produced a complete cascade.`
      : "No Laya adapter was evaluated, so this is the mock teacher baseline only.",
    "",
    laya
      ? "Metrics are computed against the labels stored in the validation JSONL. The mock column is the deterministic teacher baseline; the Laya column is the adapter served over `/v1/chat/completions` or `/v1/systemone`."
      : "Metrics are computed against the labels stored in the validation JSONL. Run without `--mock-only` to fill the Laya column.",
    "",
    "Regenerate with:",
    "",
    "```bash",
    "npm run finetune:evaluate",
    "```",
  ]
    .filter((line): line is string => line !== null)
    .join("\n");
}

/* -------------------------------------------------------------------------- */
/* CLI                                                                         */
/* -------------------------------------------------------------------------- */

function argumentValue(args: readonly string[], name: string): string | undefined {
  const prefix = `--${name}=`;
  const inline = args.find((arg) => arg.startsWith(prefix));
  if (inline) return inline.slice(prefix.length);
  const index = args.indexOf(`--${name}`);
  if (index >= 0) return args[index + 1];
  return undefined;
}

function hasFlag(args: readonly string[], name: string): boolean {
  return args.includes(`--${name}`);
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const result = await evaluateAdapter({
    ...(argumentValue(args, "data") ? { dataPath: argumentValue(args, "data")! } : {}),
    ...(argumentValue(args, "adapter")
      ? { adapterPath: argumentValue(args, "adapter")! }
      : {}),
    ...(argumentValue(args, "base-url")
      ? { baseUrl: argumentValue(args, "base-url")! }
      : {}),
    ...(argumentValue(args, "protocol")
      ? { protocol: argumentValue(args, "protocol") as LayaProtocol }
      : {}),
    ...(argumentValue(args, "limit")
      ? { limit: Number(argumentValue(args, "limit")) }
      : {}),
    ...(argumentValue(args, "out")
      ? { outputPath: argumentValue(args, "out")! }
      : {}),
    mockOnly: hasFlag(args, "mock-only"),
    requireLaya: hasFlag(args, "require-laya"),
  });

  process.stdout.write(`${result.markdown}\n`);
}

const entry = process.argv[1];
if (entry && import.meta.url === pathToFileURL(path.resolve(entry)).href) {
  main().catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
