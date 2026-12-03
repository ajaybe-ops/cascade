import {
  INCIDENT_SEVERITIES,
  SEVERITY_RANK,
  WorldStateSchema,
  customerImpactForErrorRate,
  systemStatusForErrorRate,
  type CustomerImpact,
  type IncidentSeverity,
  type WorldState,
} from "../world-model/schema.js";
import {
  HIGH_RISK_ACTIONS,
  type ActionName,
} from "../world-model/actions.js";

/**
 * Deterministic world effects for each typed action. This is the "Action" leg
 * of the State -> Decision -> Action -> State loop.
 *
 * Effects are intentionally conservative and local; a real adapter would call
 * Kubernetes, a deploy system, PagerDuty, etc., then refresh the world model
 * from telemetry instead of guessing the next state.
 */

export interface ActionEffect {
  state: WorldState;
  summary: string;
  highRisk: boolean;
}

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value));
const round4 = (value: number): number => Number(value.toFixed(4));

const IMPACT_ORDER: CustomerImpact[] = ["none", "limited", "widespread"];

function downgradeImpact(impact: CustomerImpact): CustomerImpact {
  const index = IMPACT_ORDER.indexOf(impact);
  return IMPACT_ORDER[Math.max(0, index - 1)] ?? "none";
}

function downgradeSeverity(severity: IncidentSeverity): IncidentSeverity {
  const index = Math.max(0, SEVERITY_RANK[severity] - 1);
  return INCIDENT_SEVERITIES[index] ?? "low";
}

export function applyAction(
  action: ActionName,
  current: WorldState,
  options: { now?: () => Date } = {},
): ActionEffect {
  const now = (options.now ?? (() => new Date()))();
  let errorRate = current.errorRate;
  let alerts = current.pendingAlerts;
  let severity = current.incidentSeverity;
  let deployFreeze = current.deployFreeze;
  let humanReviewQueue = current.humanReviewQueue;
  let impact = current.customerImpact;
  let summary: string;

  switch (action) {
    case "observe":
      alerts = Math.max(0, alerts - 1);
      summary = "Held position and watched telemetry.";
      break;

    case "monitor":
      errorRate = round4(clamp01(errorRate - 0.004));
      alerts = Math.max(0, alerts - 1);
      summary = "Tightened monitoring and alert thresholds.";
      break;

    case "close_incident":
      if (errorRate < 0.05) {
        severity = "low";
        alerts = 0;
        impact = "none";
        summary = "Incident resolved; returned to normal operations.";
      } else {
        summary = "Close requested but the error rate is still elevated; kept the incident open.";
      }
      break;

    case "communicate":
      impact = downgradeImpact(impact);
      summary = "Published a status update and reduced the customer-impact estimate.";
      break;

    case "scale_out":
      errorRate = round4(clamp01(errorRate * 0.72));
      alerts = Math.max(0, alerts - 1);
      summary = "Added capacity; the error rate dropped.";
      break;

    case "restart_service":
      errorRate = round4(clamp01(errorRate * 0.6));
      alerts += 1;
      summary = "Rolling restart completed; a short alert blip occurred.";
      break;

    case "rollback_deploy":
      errorRate = round4(clamp01(errorRate * 0.45));
      severity = downgradeSeverity(severity);
      deployFreeze = true;
      alerts = Math.max(0, alerts - 1);
      summary = "Rolled back the latest deploy and froze further deploys.";
      break;

    case "freeze_deploys":
      deployFreeze = true;
      errorRate = round4(clamp01(errorRate * 0.97));
      summary = "Deploy freeze applied.";
      break;

    case "page_oncall":
      humanReviewQueue += 1;
      summary = "Paged the human incident commander; review item queued.";
      break;
  }

  const state = WorldStateSchema.parse({
    ...current,
    errorRate,
    pendingAlerts: alerts,
    incidentSeverity: severity,
    deployFreeze,
    humanReviewQueue,
    customerImpact:
      action === "communicate" ? impact : customerImpactForErrorRate(errorRate),
    systemStatus: systemStatusForErrorRate(errorRate),
    updatedAt: now.toISOString(),
  });

  return {
    state,
    summary,
    highRisk: HIGH_RISK_ACTIONS.has(action),
  };
}
