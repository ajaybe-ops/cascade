/**
 * The action vocabulary is part of the world-model domain, not of the model
 * provider. The coarse level chooses a posture; the fine level may only pick
 * actions that belong to that posture. This is Cascade's answer-space pruning:
 * a narrow, typed set of executable actions reaches the policy layer.
 */

export const ACTION_CATALOG = {
  observe: "No intervention; keep watching telemetry and alerts.",
  monitor: "Increase monitoring and tighten alert thresholds for the next window.",
  close_incident: "Mark the incident resolved and return the system to normal operations.",
  communicate: "Publish a status-page or customer-facing update about the incident.",
  scale_out: "Add capacity to absorb load across the affected services.",
  restart_service: "Perform a rolling restart of the affected services.",
  rollback_deploy: "Roll back the most recent production deploy.",
  freeze_deploys: "Freeze all production deploys until a human clears the freeze.",
  page_oncall: "Page the human incident commander and open a review item.",
} as const;

export type ActionName = keyof typeof ACTION_CATALOG;

export const ACTION_NAMES = Object.keys(ACTION_CATALOG) as ActionName[];

export function isActionName(value: string): value is ActionName {
  return Object.hasOwn(ACTION_CATALOG, value);
}

export type ResponsePosture = "monitor" | "mitigate" | "escalate";

export function isResponsePosture(value: string): value is ResponsePosture {
  return value === "monitor" || value === "mitigate" || value === "escalate";
}

/**
 * Coarse posture -> fine action space. The decision engine never gets asked
 * about actions that make no sense for the current posture.
 */
export const POSTURE_ACTIONS: Record<ResponsePosture, readonly ActionName[]> = {
  monitor: ["observe", "monitor", "close_incident", "communicate"],
  mitigate: ["scale_out", "restart_service", "rollback_deploy", "freeze_deploys"],
  escalate: ["page_oncall", "rollback_deploy", "freeze_deploys", "communicate"],
};

/** Actions that may not run without passing the deterministic safety gate. */
export const HIGH_RISK_ACTIONS: ReadonlySet<ActionName> = new Set([
  "rollback_deploy",
  "restart_service",
]);

export interface ActionOption {
  name: ActionName;
  description: string;
}

export function actionsForPosture(
  posture: string,
  severityNormalized: number,
): ActionOption[] {
  const base = isResponsePosture(posture)
    ? POSTURE_ACTIONS[posture]
    : ACTION_NAMES;

  const names = new Set<ActionName>(base);
  // A critical severity can force escalation even when the coarse posture was
  // "mitigate". The fine level still gets to choose, but page_oncall is now in
  // the answer space.
  if (severityNormalized > 0.85) {
    names.add("page_oncall");
  }

  return [...names].map((name) => ({
    name,
    description: ACTION_CATALOG[name],
  }));
}
