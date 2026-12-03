import type { GuardrailConfig } from "./config.js";
import type { CascadeSummary } from "./decision-engine/cascade.js";
import {
  HIGH_RISK_ACTIONS,
  isActionName,
  type ActionName,
} from "./world-model/actions.js";
import {
  INCIDENT_SEVERITIES,
  SEVERITY_RANK,
  type IncidentSeverity,
  type WorldState,
} from "./world-model/schema.js";

/**
 * Deterministic policy layer.
 *
 * The model proposes; application code decides what may execute. All thresholds
 * here are ordinary code, not prompts, which is the TypeSafe integration
 * principle: probabilities are signals, business rules stay in your service.
 */

export type PolicyMode = "execute" | "fallback" | "review";

export interface PolicyOutcome {
  mode: PolicyMode;
  /** Action the orchestrator will actually apply. */
  action: ActionName;
  /** Raw action proposed by the fine decision level. */
  proposedAction: ActionName;
  reason: string;
  requiresReview: boolean;
  /** True when a new human-review item should be queued. */
  queueHumanReview: boolean;
  humanEscalation: boolean;
  blockedHighRisk: boolean;
  lowConfidence: boolean;
  safetyBlocked: boolean;
  cooldownBlocked: boolean;
}

export interface PolicyInput {
  state: WorldState;
  summary: CascadeSummary;
  guardrails: GuardrailConfig;
  currentTick: number;
  lastExecutedTick: (action: ActionName) => number | null;
}

function cooldownTicks(action: ActionName, guardrails: GuardrailConfig): number {
  return HIGH_RISK_ACTIONS.has(action)
    ? guardrails.highRiskCooldownTicks
    : guardrails.actionCooldownTicks;
}

function inCooldown(
  action: ActionName,
  currentTick: number,
  guardrails: GuardrailConfig,
  lastExecutedTick: (action: ActionName) => number | null,
): boolean {
  const lastTick = lastExecutedTick(action);
  if (lastTick === null) return false;
  return currentTick - lastTick < cooldownTicks(action, guardrails);
}

export function decidePolicy(input: PolicyInput): PolicyOutcome {
  const { summary, guardrails, currentTick, lastExecutedTick } = input;

  const invalidAction = !isActionName(summary.nextAction);
  const proposedAction: ActionName = isActionName(summary.nextAction)
    ? summary.nextAction
    : "observe";
  const highRisk = HIGH_RISK_ACTIONS.has(proposedAction);

  const pagedRecently = inCooldown(
    "page_oncall",
    currentTick,
    guardrails,
    lastExecutedTick,
  );
  const humanEscalation =
    summary.needsHuman > guardrails.humanReviewThreshold && !pagedRecently;
  // Destructive actions need the full confidence bar; observation and
  // mitigation get a slightly lower bar so a healthy system is not drowned in
  // review items.
  const confidenceFloor = highRisk
    ? guardrails.minActionConfidence
    : guardrails.minActionConfidence * 0.7;
  const lowConfidence = summary.actionConfidence < confidenceFloor;
  const safetyBlocked =
    highRisk && summary.safetyProbability < guardrails.minSafetyProbability;
  // `observe` is already the safe fallback. Applying a cooldown to it would
  // produce the contradictory "observe is cooling down; observe instead"
  // outcome without changing behavior.
  const cooldownBlocked =
    proposedAction !== "observe" &&
    inCooldown(proposedAction, currentTick, guardrails, lastExecutedTick);

  const requiresReview =
    summary.needsHuman > guardrails.humanReviewThreshold ||
    lowConfidence ||
    safetyBlocked ||
    invalidAction;

  let action: ActionName = proposedAction;
  let reason = `Execute ${proposedAction}: confidence ${summary.actionConfidence.toFixed(2)}, safety ${summary.safetyProbability.toFixed(2)}.`;
  let blockedHighRisk = false;

  if (invalidAction) {
    action = "observe";
    reason = `Model returned unknown action "${summary.nextAction}"; falling back to observe.`;
  } else if (lowConfidence) {
    action = "observe";
    reason = `Action confidence ${summary.actionConfidence.toFixed(2)} is below ${confidenceFloor.toFixed(2)}; observe and queue review.`;
  } else if (safetyBlocked) {
    action = "monitor";
    blockedHighRisk = true;
    reason = `Safety probability ${summary.safetyProbability.toFixed(2)} is below ${guardrails.minSafetyProbability}; blocked high-risk ${proposedAction}.`;
  } else if (cooldownBlocked) {
    action = "observe";
    reason = `${proposedAction} is cooling down (${cooldownTicks(proposedAction, guardrails)} ticks); observe instead.`;
  }

  const mode: PolicyMode = invalidAction
    ? "review"
    : action === proposedAction
      ? "execute"
      : requiresReview
        ? "review"
        : "fallback";

  return {
    mode,
    action,
    proposedAction,
    reason,
    requiresReview,
    queueHumanReview:
      (humanEscalation || lowConfidence || safetyBlocked || invalidAction) &&
      action !== "page_oncall",
    humanEscalation,
    blockedHighRisk,
    lowConfidence,
    safetyBlocked,
    cooldownBlocked,
  };
}

/* -------------------------------------------------------------------------- */
/* Severity reconciliation                                                     */
/* -------------------------------------------------------------------------- */

export interface SeverityReconciliation {
  severity: IncidentSeverity;
  normalizedScore: number;
  changed: boolean;
  direction: "upgrade" | "downgrade" | "hold";
}

/**
 * Maps the probability-weighted Score answer onto the world model's severity
 * enum. A normalized score above CRITICAL_SEVERITY_SCORE (0.7 by default)
 * becomes critical. Upgrades are immediate; downgrades need stronger evidence
 * to avoid oscillation (hysteresis).
 */
export function reconcileSeverity(
  current: IncidentSeverity,
  score: number,
  levelCount: number,
  criticalThreshold: number,
): SeverityReconciliation {
  const maxScore = Math.max(1, levelCount - 1);
  const normalized = Math.min(1, Math.max(0, score / maxScore));

  const target: IncidentSeverity =
    normalized >= criticalThreshold
      ? "critical"
      : normalized >= 0.5
        ? "high"
        : normalized >= 0.25
          ? "medium"
          : "low";

  const currentRank = SEVERITY_RANK[current];
  const targetRank = SEVERITY_RANK[target];

  if (targetRank > currentRank) {
    return {
      severity: target,
      normalizedScore: normalized,
      changed: true,
      direction: "upgrade",
    };
  }

  if (targetRank < currentRank && normalized < 0.35) {
    return {
      severity: target,
      normalizedScore: normalized,
      changed: true,
      direction: "downgrade",
    };
  }

  return {
    severity: current,
    normalizedScore: normalized,
    changed: false,
    direction: "hold",
  };
}

/** Used by tests and docs to show the full ordered scale. */
export const SEVERITY_SCALE = INCIDENT_SEVERITIES;
