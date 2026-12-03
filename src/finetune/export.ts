import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { z } from "zod";
import {
  buildLevel0Questions,
  buildLevel1Questions,
  buildLevel2Questions,
} from "../decision-engine/cascade.js";
import {
  QuestionMapSchema,
  normalizeAnswers,
  type Answer,
  type AnswersFor,
  type QuestionMap,
  type RawAnswer,
} from "../decision-engine/contracts.js";
import { MockDecisionModel } from "../decision-engine/mock-model.js";
import {
  SERVICES,
  WorldStateSchema,
  customerImpactForErrorRate,
  systemStatusForErrorRate,
  type WorldState,
} from "../world-model/schema.js";
import { WorldModelStore } from "../world-model/store.js";
import { splitRecords, writeJsonl, groupRecords } from "./io.js";
import {
  TrainingRecordSchema,
  alignDistribution,
  labelsFromAnswers,
  stateGroupId,
  type TrainingLevel,
  type TrainingRecord,
} from "./schema.js";

/**
 * Export Cascade decision history as Laya-ready JSONL.
 *
 * One line is one decision level (sketch / refine / act): a validated state, the
 * exact typed questions that were asked, and the labels. History contributes the
 * model's recorded answers; when history is thin, the mock engine's deterministic
 * rules generate synthetic teacher labels over a deterministic state grid.
 *
 * The output is split 80/20 by state, not by record, so every level of a state
 * stays on one side of the split.
 */

const DEFAULT_DATA_DIR = "./finetune-data";
const DEFAULT_SYNTHETIC_STATES = 600;
const MIN_SYNTHETIC_STATES = 500;
const DEFAULT_VAL_FRACTION = 0.2;
const DEFAULT_SEED = 42;

/* -------------------------------------------------------------------------- */
/* Stored trajectory decoding                                                  */
/* -------------------------------------------------------------------------- */

const StoredLevelSchema = z
  .object({
    name: z.enum(["sketch", "refine", "act"]),
    questions: QuestionMapSchema,
    answers: z.record(z.string(), z.unknown()),
  })
  .passthrough();

const StoredTrajectorySchema = z
  .object({
    state: WorldStateSchema,
    levels: z.object({
      l0: StoredLevelSchema,
      l1: StoredLevelSchema,
      l2: StoredLevelSchema,
    }),
  })
  .passthrough();

type StoredLevel = z.infer<typeof StoredLevelSchema>;

function decodeStoredLevel(level: StoredLevel): {
  questions: QuestionMap;
  answers: AnswersFor<QuestionMap>;
} | null {
  try {
    const answers = normalizeAnswers(
      level.questions,
      level.answers as Record<string, RawAnswer>,
    );
    return { questions: level.questions, answers };
  } catch {
    // A trajectory written by an older build may not satisfy today's contract.
    // Skipping one level is better than failing the whole export.
    return null;
  }
}

function recordFromLevel(input: {
  state: WorldState;
  level: TrainingLevel;
  questions: QuestionMap;
  answers: AnswersFor<QuestionMap>;
  source: "history" | "synthetic";
  id: string;
  groupId: string;
  teacher: "mock" | "policy" | "recorded-model";
  tick?: number;
  decisionRunId?: number;
  actionMode?: string;
  finalAction?: string | null;
}): TrainingRecord | null {
  let answers = input.answers;

  // The recorded policy action is the label the system actually acted on. When
  // it is a valid option at the act level, align the action distribution to it.
  // Policy fallbacks such as `observe` after a `mitigate` posture are not in the
  // act-level criteria, so they are left out rather than taught as invalid.
  let teacher = input.teacher;
  const nextAction = answers.next_action;
  if (
    input.level === "act" &&
    input.finalAction &&
    nextAction?.type === "choice" &&
    input.finalAction in questionsCriteria(input.questions, "next_action") &&
    nextAction.choice !== input.finalAction
  ) {
    const probabilities = alignDistribution(
      nextAction.probabilities,
      input.finalAction,
    );
    answers = {
      ...answers,
      next_action: {
        ...nextAction,
        choice: input.finalAction,
        probabilities,
        confidence: Math.max(
          nextAction.confidence,
          ...Object.values(probabilities),
        ),
      },
    } as AnswersFor<QuestionMap>;
    teacher = "policy";
  }

  let labels: ReturnType<typeof labelsFromAnswers>;
  try {
    labels = labelsFromAnswers(input.questions, answers);
  } catch {
    return null;
  }

  const parsed = TrainingRecordSchema.safeParse({
    id: input.id,
    source: input.source,
    level: input.level,
    state: input.state,
    questions: input.questions,
    expected: labels.expected,
    gold: labels.gold,
    metadata: {
      teacher,
      groupId: input.groupId,
      ...(input.tick !== undefined ? { tick: input.tick } : {}),
      ...(input.decisionRunId !== undefined
        ? { decisionRunId: input.decisionRunId }
        : {}),
      ...(input.actionMode !== undefined
        ? { actionMode: input.actionMode }
        : {}),
    },
  });

  return parsed.success ? parsed.data : null;
}

function questionsCriteria(
  questions: QuestionMap,
  id: string,
): Record<string, unknown> {
  const question = questions[id];
  if (!question || question.type !== "choice") return {};
  return question.criteria;
}

/* -------------------------------------------------------------------------- */
/* History                                                                     */
/* -------------------------------------------------------------------------- */

export interface HistoryRecord {
  id: number;
  tick: number;
  stateRevision: number;
  trajectory: unknown;
  finalAction: string | null;
}

export interface HistoryExtraction {
  records: TrainingRecord[];
  runs: number;
  invalidRuns: number;
  duplicateLevels: number;
}

export function recordsFromHistory(runs: readonly HistoryRecord[]): HistoryExtraction {
  const records: TrainingRecord[] = [];
  const seen = new Set<string>();
  let invalidRuns = 0;
  let duplicateLevels = 0;

  for (const run of runs) {
    const parsed = StoredTrajectorySchema.safeParse(run.trajectory);
    if (!parsed.success) {
      invalidRuns += 1;
      continue;
    }

    const { state, levels } = parsed.data;
    const groupId = stateGroupId(state);
    const entries: Array<[TrainingLevel, StoredLevel]> = [
      ["sketch", levels.l0],
      ["refine", levels.l1],
      ["act", levels.l2],
    ];

    for (const [level, stored] of entries) {
      const key = `${groupId}:${level}`;
      if (seen.has(key)) {
        duplicateLevels += 1;
        continue;
      }

      const decoded = decodeStoredLevel(stored);
      if (!decoded) continue;

      const record = recordFromLevel({
        state,
        level,
        questions: decoded.questions,
        answers: decoded.answers,
        source: "history",
        id: `${groupId}:${level}:run-${run.id}`,
        groupId,
        teacher: "recorded-model",
        tick: run.tick,
        decisionRunId: run.id,
        ...(run.finalAction ? { finalAction: run.finalAction } : {}),
      });

      if (record) {
        records.push(record);
        seen.add(key);
      }
    }
  }

  return { records, runs: runs.length, invalidRuns, duplicateLevels };
}

export function loadHistory(
  databasePath: string,
  limit: number,
): HistoryRecord[] {
  if (databasePath !== ":memory:" && !fs.existsSync(path.resolve(databasePath))) {
    return [];
  }

  const store = new WorldModelStore(databasePath);
  try {
    return store.recentDecisionRuns(limit).map((run) => ({
      id: run.id,
      tick: run.tick,
      stateRevision: run.stateRevision,
      trajectory: run.trajectory,
      finalAction: run.finalAction,
    }));
  } finally {
    store.close();
  }
}

/* -------------------------------------------------------------------------- */
/* Synthetic teacher data                                                      */
/* -------------------------------------------------------------------------- */

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function pick<T>(values: readonly T[], random: () => number): T {
  return values[Math.min(values.length - 1, Math.floor(random() * values.length))]!;
}

function shuffled<T>(values: readonly T[], random: () => number): T[] {
  const copy = [...values];
  for (let index = copy.length - 1; index > 0; index -= 1) {
    const swap = Math.floor(random() * (index + 1));
    [copy[index], copy[swap]] = [copy[swap]!, copy[index]!];
  }
  return copy;
}

const SEVERITY_BANDS: Record<
  WorldState["incidentSeverity"],
  readonly [number, number]
> = {
  low: [0.001, 0.035],
  medium: [0.02, 0.09],
  high: [0.05, 0.18],
  critical: [0.12, 0.42],
};

const SEVERITY_WEIGHTS: readonly WorldState["incidentSeverity"][] = [
  "low",
  "low",
  "low",
  "medium",
  "medium",
  "medium",
  "high",
  "high",
  "critical",
];

function serviceCount(severity: WorldState["incidentSeverity"], random: () => number): number {
  const ranges: Record<WorldState["incidentSeverity"], readonly [number, number]> = {
    low: [0, 1],
    medium: [0, 2],
    high: [1, 3],
    critical: [2, 4],
  };
  const [min, max] = ranges[severity];
  return min + Math.floor(random() * (max - min + 1));
}

const SYNTHETIC_EPOCH = Date.UTC(2026, 0, 1, 0, 0, 0);

export function generateSyntheticStates(count: number, seed = DEFAULT_SEED): WorldState[] {
  const random = mulberry32(seed);
  const states: WorldState[] = [];

  for (let index = 0; index < count; index += 1) {
    const severity = pick(SEVERITY_WEIGHTS, random);
    const [low, high] = SEVERITY_BANDS[severity];
    const errorRate = Number((low + random() * (high - low)).toFixed(4));
    const updatedAt = new Date(SYNTHETIC_EPOCH + index * 60_000).toISOString();
    const deployAgeMinutes = 5 + Math.floor(random() * 240);
    const lastDeployTimestamp = new Date(
      Date.parse(updatedAt) - deployAgeMinutes * 60_000,
    ).toISOString();

    const affectedServices = shuffled(SERVICES, random).slice(
      0,
      serviceCount(severity, random),
    );

    const alertBase: Record<WorldState["incidentSeverity"], number> = {
      low: 0,
      medium: 1,
      high: 3,
      critical: 5,
    };

    states.push(
      WorldStateSchema.parse({
        incidentId: `SYN-${String(index + 1).padStart(4, "0")}`,
        incidentSeverity: severity,
        systemStatus: systemStatusForErrorRate(errorRate),
        affectedServices,
        errorRate,
        pendingAlerts:
          alertBase[severity] +
          Math.floor(random() * 4) +
          Math.round(errorRate * 20),
        customerImpact: customerImpactForErrorRate(errorRate),
        lastDeployTimestamp,
        deployFreeze: random() < 0.15,
        humanReviewQueue: random() < 0.2 ? 1 + Math.floor(random() * 3) : 0,
        updatedAt,
      }),
    );
  }

  return states;
}

/**
 * Run the mock engine's own cascade rules over a state and return one labelled
 * record per level. The mock is pinned to the state's timestamp so deploy-age
 * signals are evaluated at decision time, not at export time.
 */
export function recordsForState(
  state: WorldState,
  source: "history" | "synthetic",
  options: { groupId?: string; idPrefix?: string; tick?: number } = {},
): TrainingRecord[] {
  const mock = new MockDecisionModel({
    now: () => new Date(state.updatedAt),
  });
  const groupId = options.groupId ?? stateGroupId(state);
  const prefix = options.idPrefix ?? `${groupId}:${source}`;

  const l0Questions = buildLevel0Questions();
  const l0Answers = mock.answer(state, l0Questions);
  const l1Questions = buildLevel1Questions(state, l0Answers);
  const l1Answers = mock.answer(state, l1Questions);
  const l2Questions = buildLevel2Questions(state, l0Answers, l1Answers);
  const l2Answers = mock.answer(state, l2Questions);

  const entries: Array<[
    TrainingLevel,
    QuestionMap,
    AnswersFor<QuestionMap>,
  ]> = [
    ["sketch", l0Questions, l0Answers],
    ["refine", l1Questions, l1Answers],
    ["act", l2Questions, l2Answers],
  ];

  const records: TrainingRecord[] = [];
  for (const [level, questions, answers] of entries) {
    const record = recordFromLevel({
      state,
      level,
      questions,
      answers,
      source,
      id: `${prefix}:${level}`,
      groupId,
      teacher: "mock",
      ...(options.tick !== undefined ? { tick: options.tick } : {}),
    });
    if (record) records.push(record);
  }
  return records;
}

export function generateSyntheticRecords(
  stateCount: number,
  seed = DEFAULT_SEED,
): TrainingRecord[] {
  const records: TrainingRecord[] = [];
  for (const state of generateSyntheticStates(stateCount, seed)) {
    records.push(...recordsForState(state, "synthetic", { idPrefix: `${state.incidentId}:synthetic` }));
  }
  return records;
}

/* -------------------------------------------------------------------------- */
/* Export orchestration                                                        */
/* -------------------------------------------------------------------------- */

export interface ExportOptions {
  databasePath?: string;
  outputDir?: string;
  valFraction?: number;
  seed?: number;
  historyLimit?: number;
  /** `undefined` chooses automatically; 0 disables synthetic data. */
  syntheticStates?: number;
  now?: () => Date;
}

export interface ExportManifest {
  generatedAt: string;
  seed: number;
  valFraction: number;
  history: {
    runs: number;
    groups: number;
    invalidRuns: number;
    duplicateLevels: number;
    records: number;
  };
  synthetic: {
    states: number;
    records: number;
  };
  split: {
    groups: number;
    trainGroups: number;
    valGroups: number;
    trainRecords: number;
    valRecords: number;
  };
  sources: Record<string, number>;
  levels: Record<string, number>;
  files: {
    train: string;
    val: string;
    manifest: string;
  };
}

export interface ExportResult {
  manifest: ExportManifest;
  train: TrainingRecord[];
  val: TrainingRecord[];
}

export function exportFinetuneData(options: ExportOptions = {}): ExportResult {
  const outputDir = path.resolve(options.outputDir ?? DEFAULT_DATA_DIR);
  const seed = options.seed ?? DEFAULT_SEED;
  const valFraction = options.valFraction ?? DEFAULT_VAL_FRACTION;
  const databasePath = options.databasePath ?? "./data/cascade.db";
  const historyLimit = options.historyLimit ?? 5_000;

  const historyRuns = loadHistory(databasePath, historyLimit);
  const history = recordsFromHistory(historyRuns);
  const historyGroups = groupRecords(history.records).size;

  const syntheticStates =
    options.syntheticStates !== undefined
      ? Math.max(0, Math.floor(options.syntheticStates))
      : historyGroups < MIN_SYNTHETIC_STATES
        ? DEFAULT_SYNTHETIC_STATES
        : 0;

  const syntheticRecords =
    syntheticStates > 0 ? generateSyntheticRecords(syntheticStates, seed) : [];

  const records = [...history.records, ...syntheticRecords];
  if (records.length === 0) {
    throw new Error(
      "No training records were produced. Add decision history or allow synthetic data.",
    );
  }

  const split = splitRecords(records, { valFraction, seed });

  const trainFile = path.join(outputDir, "cascade-train.jsonl");
  const valFile = path.join(outputDir, "cascade-val.jsonl");
  const manifestFile = path.join(outputDir, "manifest.json");

  writeJsonl(trainFile, split.train);
  writeJsonl(valFile, split.val);

  const countBy = (
    pairs: readonly (readonly [string, string])[],
  ): Record<string, number> => {
    const counts: Record<string, number> = {};
    for (const [, key] of pairs) {
      counts[key] = (counts[key] ?? 0) + 1;
    }
    return counts;
  };

  const manifest: ExportManifest = {
    generatedAt: (options.now ?? (() => new Date()))().toISOString(),
    seed,
    valFraction,
    history: {
      runs: history.runs,
      groups: historyGroups,
      invalidRuns: history.invalidRuns,
      duplicateLevels: history.duplicateLevels,
      records: history.records.length,
    },
    synthetic: {
      states: syntheticStates,
      records: syntheticRecords.length,
    },
    split: {
      groups: split.groups,
      trainGroups: split.trainGroups,
      valGroups: split.valGroups,
      trainRecords: split.train.length,
      valRecords: split.val.length,
    },
    sources: countBy(
      records.map((record) => [record.id, record.source] as const),
    ),
    levels: countBy(
      records.map((record) => [record.id, record.level] as const),
    ),
    files: { train: trainFile, val: valFile, manifest: manifestFile },
  };

  fs.mkdirSync(outputDir, { recursive: true });
  fs.writeFileSync(
    manifestFile,
    `${JSON.stringify(manifest, null, 2)}\n`,
    "utf8",
  );

  return { manifest, train: split.train, val: split.val };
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
  const syntheticRaw = argumentValue(args, "synthetic");
  const result = exportFinetuneData({
    ...(argumentValue(args, "db")
      ? { databasePath: argumentValue(args, "db")! }
      : {}),
    ...(argumentValue(args, "out")
      ? { outputDir: argumentValue(args, "out")! }
      : {}),
    ...(argumentValue(args, "seed")
      ? { seed: Number(argumentValue(args, "seed")) }
      : {}),
    ...(argumentValue(args, "val-fraction")
      ? { valFraction: Number(argumentValue(args, "val-fraction")) }
      : {}),
    ...(argumentValue(args, "history-limit")
      ? { historyLimit: Number(argumentValue(args, "history-limit")) }
      : {}),
    ...(hasFlag(args, "no-synthetic")
      ? { syntheticStates: 0 }
      : syntheticRaw !== undefined
        ? { syntheticStates: Number(syntheticRaw) }
        : {}),
  });

  process.stdout.write(`${JSON.stringify(result.manifest, null, 2)}\n`);
}

const entry = process.argv[1];
if (entry && import.meta.url === pathToFileURL(path.resolve(entry)).href) {
  main().catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
