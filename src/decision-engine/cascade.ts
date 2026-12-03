import {
  choiceQuestion,
  noulQuestion,
  scoreQuestion,
  type AnswersFor,
  type DecisionResult,
  type QuestionMap,
  type TokenUsage,
} from "./contracts.js";
import {
  entropyBits,
  normalizedEntropy,
} from "./uncertainty.js";
import { summarizeWorldState, type WorldState } from "../world-model/schema.js";
import {
  actionsForPosture,
  type ActionOption,
} from "../world-model/actions.js";

/**
 * Cascade — the NCM x TypeSafe synthesis.
 *
 * Each HTTP request is one "concept level":
 *
 *   L0 sketch   situation, posture, customer risk      (3 questions, parallel)
 *   L1 refine   severity, human takeover               (2 questions, parallel)
 *   L2 act      concrete action, automation safety     (2 questions, parallel)
 *
 * Coarse answers are written into the fine levels' instructions and prune the
 * fine action space (NCM's coarse-to-fine refinement). Questions inside a
 * level run in parallel in one request (TypeSafe's parallelism). The whole run
 * is persisted as a trajectory, so you can replay how a decision was refined.
 */

export interface DecisionClient {
  decide<Q extends QuestionMap>(
    state: unknown,
    questions: Q,
    options?: { signal?: AbortSignal },
  ): Promise<DecisionResult<Q>>;
}

const SEVERITY_LEVELS = ["Low", "Medium", "High", "Critical"] as const;

/* -------------------------------------------------------------------------- */
/* Level 0 — the coarse sketch                                                 */
/* -------------------------------------------------------------------------- */

export function buildLevel0Questions() {
  return {
    situation: choiceQuestion(
      "Classify the current operating situation of this production incident. Use system status, error rate, customer impact, alert volume and affected services.",
      {
        steady: "Healthy or fully recovered; normal operations.",
        degrading: "Errors or alerts are rising but the system is still serving traffic.",
        outage: "Customer-facing outage or a large share of requests failing.",
        recovering: "The system is improving after mitigation or rollback.",
      },
    ),
    posture: choiceQuestion(
      "Choose the immediate response posture for the next few minutes.",
      {
        monitor: "Stable or recovering; observe, do not intervene.",
        mitigate: "Degraded but recoverable with a bounded automated remediation.",
        escalate: "Customer-visible, severe, or beyond safe autonomous remediation.",
      },
    ),
    customer_risk: noulQuestion(
      "Is there material customer-visible impact right now, or is it likely within the next 10 minutes?",
      {
        true: "Customers are affected or imminently at risk.",
        false: "No meaningful customer-visible impact is expected.",
      },
    ),
  } satisfies QuestionMap;
}

export type L0Questions = ReturnType<typeof buildLevel0Questions>;
export type L0Answers = AnswersFor<L0Questions>;

/* -------------------------------------------------------------------------- */
/* Level 1 — refine severity and human need                                    */
/* -------------------------------------------------------------------------- */

export function buildLevel1Questions(_state: WorldState, l0: L0Answers) {
  const coarseDecision = {
    situation: l0.situation.choice,
    posture: l0.posture.choice,
    customer_risk: Number(l0.customer_risk.noul.toFixed(3)),
  };

  return {
    severity_level: scoreQuestion(
      {
        question:
          "Rate the incident severity on the ordered scale, from Low to Critical.",
        coarse_decision: coarseDecision,
      },
      [...SEVERITY_LEVELS],
    ),
    needs_human: noulQuestion(
      {
        question:
          "Should a human incident commander take over this incident now?",
        coarse_decision: coarseDecision,
      },
      {
        true: "The incident is severe, ambiguous, or risky enough that a person should own it.",
        false: "The system can continue handling this incident autonomously.",
      },
    ),
  } satisfies QuestionMap;
}

export type L1Questions = ReturnType<typeof buildLevel1Questions>;
export type L1Answers = AnswersFor<L1Questions>;

/* -------------------------------------------------------------------------- */
/* Level 2 — the concrete action                                               */
/* -------------------------------------------------------------------------- */

export function buildLevel2Questions(
  _state: WorldState,
  l0: L0Answers,
  l1: L1Answers,
): {
  next_action: ReturnType<typeof choiceQuestion>;
  safe_to_auto_remediate: ReturnType<typeof noulQuestion>;
} {
  const severityNormalized = l1.severity_level.score / (SEVERITY_LEVELS.length - 1);
  const actionOptions = actionsForPosture(l0.posture.choice, severityNormalized);

  const criteria: Record<string, string> = {};
  for (const option of actionOptions) {
    criteria[option.name] = option.description;
  }

  const coarseDecision = {
    situation: l0.situation.choice,
    posture: l0.posture.choice,
    customer_risk: Number(l0.customer_risk.noul.toFixed(3)),
    severity: l1.severity_level.legend[String(Math.round(l1.severity_level.score))] ?? "Unknown",
    severity_score: Number(l1.severity_level.score.toFixed(2)),
    needs_human: Number(l1.needs_human.noul.toFixed(3)),
  };

  return {
    next_action: choiceQuestion(
      {
        question:
          "Choose the single next action. Only actions in the criteria are allowed.",
        coarse_decision: coarseDecision,
      },
      criteria,
    ),
    safe_to_auto_remediate: noulQuestion(
      {
        question:
          "Is it safe to apply an automated remediation to this system right now, without waiting for human approval?",
        coarse_decision: coarseDecision,
        note: "This is a general safety judgment; it is evaluated independently of the action choice.",
      },
      {
        true: "Automated remediation is safe and reversible at this moment.",
        false: "A person should approve or perform remediation first.",
      },
    ),
  } satisfies QuestionMap;
}

export type L2Questions = ReturnType<typeof buildLevel2Questions>;
export type L2Answers = AnswersFor<L2Questions>;

/* -------------------------------------------------------------------------- */
/* Trajectory                                                                  */
/* -------------------------------------------------------------------------- */

export interface CascadeLevel<A> {
  name: "sketch" | "refine" | "act";
  questions: QuestionMap;
  answers: A;
  /** Model-reported latency for this level. */
  durationMs: number;
  usage: TokenUsage;
  creditsUsed?: number;
  /** Normalized entropy of this level's primary answer distribution. */
  entropy: number;
}

export interface CascadeSummary {
  situation: string;
  posture: string;
  customerRisk: number;
  severityScore: number;
  severityNormalized: number;
  severityLabel: string;
  severityLevelCount: number;
  needsHuman: number;
  nextAction: string;
  actionConfidence: number;
  safetyProbability: number;
  postureEntropy: number;
  actionEntropy: number;
  /** Positive means the fine action distribution was more decisive. */
  uncertaintyReduction: number;
  calls: number;
  questionCount: number;
  totalElapsedMs: number;
  wallClockMs: number;
  usage: TokenUsage;
  creditsUsed?: number;
}

export interface CascadeRun {
  tick: number;
  stateRevision: number;
  startedAt: string;
  state: WorldState;
  levels: {
    l0: CascadeLevel<L0Answers>;
    l1: CascadeLevel<L1Answers>;
    l2: CascadeLevel<L2Answers>;
  };
  summary: CascadeSummary;
}

export interface RunCascadeOptions {
  tick: number;
  stateRevision: number;
  signal?: AbortSignal;
  now?: () => Date;
}

function addUsage(left: TokenUsage, right: TokenUsage): TokenUsage {
  return {
    inputTokens: left.inputTokens + right.inputTokens,
    outputTokens: left.outputTokens + right.outputTokens,
    ...(left.costUsd !== undefined || right.costUsd !== undefined
      ? { costUsd: (left.costUsd ?? 0) + (right.costUsd ?? 0) }
      : {}),
  };
}

const ZERO_USAGE: TokenUsage = { inputTokens: 0, outputTokens: 0 };

function level<A>(
  name: CascadeLevel<A>["name"],
  questions: QuestionMap,
  result: DecisionResult<QuestionMap>,
  entropy: number,
): CascadeLevel<A> {
  return {
    name,
    questions,
    answers: result.answers as A,
    durationMs: result.elapsedMs,
    usage: result.usage,
    ...(result.creditsUsed !== undefined ? { creditsUsed: result.creditsUsed } : {}),
    entropy,
  };
}

export async function runCascade(
  client: DecisionClient,
  state: WorldState,
  options: RunCascadeOptions,
): Promise<CascadeRun> {
  const now = options.now ?? (() => new Date());
  const startedAt = now().toISOString();
  const wallStart = performance.now();

  const l0Questions = buildLevel0Questions();
  const l0Result = await client.decide(state, l0Questions, {
    ...(options.signal ? { signal: options.signal } : {}),
  });

  const l1Questions = buildLevel1Questions(state, l0Result.answers);
  const l1Result = await client.decide(state, l1Questions, {
    ...(options.signal ? { signal: options.signal } : {}),
  });

  const l2Questions = buildLevel2Questions(state, l0Result.answers, l1Result.answers);
  const l2Result = await client.decide(state, l2Questions, {
    ...(options.signal ? { signal: options.signal } : {}),
  });

  const severityNormalized =
    l1Result.answers.severity_level.score / (SEVERITY_LEVELS.length - 1);
  const severityIndex = Math.round(l1Result.answers.severity_level.score);
  const severityLabel =
    l1Result.answers.severity_level.legend[String(severityIndex)] ?? "Unknown";

  const postureEntropy = normalizedEntropy(l0Result.answers.posture.probabilities);
  const actionEntropy = normalizedEntropy(l2Result.answers.next_action.probabilities);

  const usage = [l0Result.usage, l1Result.usage, l2Result.usage].reduce(
    addUsage,
    ZERO_USAGE,
  );
  const credits = [l0Result.creditsUsed, l1Result.creditsUsed, l2Result.creditsUsed].filter(
    (value): value is number => value !== undefined,
  );

  const summary: CascadeSummary = {
    situation: l0Result.answers.situation.choice,
    posture: l0Result.answers.posture.choice,
    customerRisk: l0Result.answers.customer_risk.noul,
    severityScore: l1Result.answers.severity_level.score,
    severityNormalized,
    severityLabel,
    severityLevelCount: SEVERITY_LEVELS.length,
    needsHuman: l1Result.answers.needs_human.noul,
    nextAction: l2Result.answers.next_action.choice,
    actionConfidence: l2Result.answers.next_action.confidence,
    safetyProbability: l2Result.answers.safe_to_auto_remediate.noul,
    postureEntropy,
    actionEntropy,
    uncertaintyReduction: postureEntropy - actionEntropy,
    calls: 3,
    questionCount:
      Object.keys(l0Questions).length +
      Object.keys(l1Questions).length +
      Object.keys(l2Questions).length,
    totalElapsedMs:
      l0Result.elapsedMs + l1Result.elapsedMs + l2Result.elapsedMs,
    wallClockMs: Math.round(performance.now() - wallStart),
    usage,
    ...(credits.length > 0
      ? { creditsUsed: credits.reduce((sum, value) => sum + value, 0) }
      : {}),
  };

  return {
    tick: options.tick,
    stateRevision: options.stateRevision,
    startedAt,
    state,
    levels: {
      l0: level("sketch", l0Questions, l0Result, postureEntropy),
      l1: level(
        "refine",
        l1Questions,
        l1Result,
        normalizedEntropy(l1Result.answers.severity_level.probabilities),
      ),
      l2: level("act", l2Questions, l2Result, actionEntropy),
    },
    summary,
  };
}

/** Convenience for logs/tests: the raw option space offered at the fine level. */
export function fineActionOptions(run: CascadeRun): ActionOption[] {
  const severityNormalized =
    run.levels.l1.answers.severity_level.score / (SEVERITY_LEVELS.length - 1);
  return actionsForPosture(run.levels.l0.answers.posture.choice, severityNormalized);
}

export { entropyBits };
