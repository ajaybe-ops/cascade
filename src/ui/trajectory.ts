import type { CascadeRun } from "../decision-engine/cascade.js";
import { meter, topProbability } from "../decision-engine/uncertainty.js";
import type { PolicyOutcome } from "../policy.js";
import type { WorldState } from "../world-model/schema.js";

/**
 * NCM-style trajectory view. It makes the coarse-to-fine structure visible:
 * one line per level, with the typed answer, its probability, and the
 * uncertainty meter narrowing toward the concrete action.
 */

export interface TrajectoryView {
  run: CascadeRun;
  policy: PolicyOutcome;
  before: WorldState;
  after: WorldState;
  actionSummary: string;
  driftEvents: string[];
  severityChange?: {
    from: WorldState["incidentSeverity"];
    to: WorldState["incidentSeverity"];
  };
}

function pad(value: number, width = 2): string {
  return String(value).padStart(width, "0");
}

function services(state: WorldState): string {
  return state.affectedServices.length > 0 ? state.affectedServices.join(",") : "-";
}

export function renderTrajectory(view: TrajectoryView): string {
  const { run, policy, before, after } = view;
  const s = run.summary;

  const lines: string[] = [];
  lines.push(
    `tick ${pad(run.tick)}  rev ${run.stateRevision}  ` +
      `${s.calls} calls / ${s.questionCount} questions  ` +
      `${s.totalElapsedMs}ms (${s.wallClockMs}ms wall)`,
  );

  if (view.driftEvents.length > 0) {
    lines.push(`  drift   ${view.driftEvents.join("; ")}`);
  }

  lines.push(
    `  state   ${before.systemStatus} | err ${before.errorRate.toFixed(3)} | ` +
      `impact ${before.customerImpact} | alerts ${before.pendingAlerts} | ` +
      `svc ${services(before)}`,
  );

  lines.push(
    `  L0      situation=${s.situation} (${topProbability(run.levels.l0.answers.situation.probabilities).toFixed(2)}) | ` +
      `posture=${s.posture} (${topProbability(run.levels.l0.answers.posture.probabilities).toFixed(2)}) | ` +
      `customer_risk=${s.customerRisk.toFixed(2)}`,
  );

  lines.push(
    `  L1      severity=${s.severityScore.toFixed(2)}/${s.severityLevelCount - 1} ${s.severityLabel} | ` +
      `needs_human=${s.needsHuman.toFixed(2)} ${meter(s.needsHuman)}`,
  );

  lines.push(
    `  L2      action=${s.nextAction} (${s.actionConfidence.toFixed(2)}) | ` +
      `safety=${s.safetyProbability.toFixed(2)} ${meter(s.safetyProbability)}`,
  );

  const policyTag =
    policy.mode === "execute" ? "EXECUTE" : policy.mode === "fallback" ? "FALLBACK" : "REVIEW";
  lines.push(
    `  policy  ${policyTag} ${policy.action} | ${policy.reason}` +
      (policy.queueHumanReview ? " [human review queued]" : ""),
  );

  if (view.severityChange) {
    lines.push(
      `  severity ${view.severityChange.from} -> ${view.severityChange.to} (reconciled from score)`,
    );
  }

  lines.push(
    `  effect  err ${before.errorRate.toFixed(3)} -> ${after.errorRate.toFixed(3)} | ` +
      `${before.systemStatus} -> ${after.systemStatus} | ${view.actionSummary}`,
  );

  return lines.join("\n");
}

export function renderBanner(input: {
  engineUrl: string;
  model: string;
  databasePath: string;
  tickIntervalMs: number;
}): string {
  return [
    "CASCADE  world-model-aware, coarse-to-fine typed decisions",
    `  engine   ${input.engineUrl}`,
    `  model    ${input.model}`,
    `  world    ${input.databasePath}`,
    `  cadence  ${input.tickIntervalMs}ms per tick (3 typed calls per tick)`,
    "  loop     state -> sketch -> refine -> act -> policy -> action -> state",
    "",
  ].join("\n");
}
