import { z } from "zod";

/**
 * The world model is the single source of truth for the domain. It is a strict
 * Zod contract: the same schema validates what the orchestrator persists, what
 * it sends to the decision engine, and what the engine receives back.
 *
 * Domain: an IT incident-response system.
 */

export const SERVICES = [
  "api-gateway",
  "checkout",
  "payments",
  "auth",
  "search",
  "notifications",
] as const;

export const INCIDENT_SEVERITIES = ["low", "medium", "high", "critical"] as const;
export const SYSTEM_STATUSES = ["healthy", "degraded", "outage"] as const;
export const CUSTOMER_IMPACTS = ["none", "limited", "widespread"] as const;

export const ServiceSchema = z.enum(SERVICES);
export const IncidentSeveritySchema = z.enum(INCIDENT_SEVERITIES);
export const SystemStatusSchema = z.enum(SYSTEM_STATUSES);
export const CustomerImpactSchema = z.enum(CUSTOMER_IMPACTS);

export type Service = z.infer<typeof ServiceSchema>;
export type IncidentSeverity = z.infer<typeof IncidentSeveritySchema>;
export type SystemStatus = z.infer<typeof SystemStatusSchema>;
export type CustomerImpact = z.infer<typeof CustomerImpactSchema>;

export const WorldStateSchema = z
  .object({
    /** Stable identifier for the incident being managed. */
    incidentId: z.string().min(1).max(64),

    incidentSeverity: IncidentSeveritySchema,
    systemStatus: SystemStatusSchema,

    /** Services currently known to be affected. Duplicates are a contract error. */
    affectedServices: z
      .array(ServiceSchema)
      .max(SERVICES.length)
      .refine(
        (services) => new Set(services).size === services.length,
        "affectedServices must not contain duplicates",
      ),

    /** Fraction of requests failing, 0..1. */
    errorRate: z.number().min(0).max(1),

    /** Alerts waiting in the on-call queue. */
    pendingAlerts: z.number().int().min(0).max(10_000),

    customerImpact: CustomerImpactSchema,

    /** ISO-8601 timestamp of the most recent production deploy. */
    lastDeployTimestamp: z.iso.datetime(),

    /** A deploy freeze blocks the simulator from shipping new versions. */
    deployFreeze: z.boolean(),

    /** Items waiting for a human decision. */
    humanReviewQueue: z.number().int().min(0).max(10_000),

    updatedAt: z.iso.datetime(),
  })
  .strict();

export type WorldState = z.infer<typeof WorldStateSchema>;

export const SEVERITY_RANK: Record<IncidentSeverity, number> = {
  low: 0,
  medium: 1,
  high: 2,
  critical: 3,
};

export const IMPACT_RANK: Record<CustomerImpact, number> = {
  none: 0,
  limited: 1,
  widespread: 2,
};

export function severityAtLeast(
  severity: IncidentSeverity,
  threshold: IncidentSeverity,
): boolean {
  return SEVERITY_RANK[severity] >= SEVERITY_RANK[threshold];
}

/** Domain rules that map raw telemetry to the world model's enums. */
export function systemStatusForErrorRate(errorRate: number): SystemStatus {
  if (errorRate >= 0.18) return "outage";
  if (errorRate >= 0.045) return "degraded";
  return "healthy";
}

export function customerImpactForErrorRate(errorRate: number): CustomerImpact {
  if (errorRate >= 0.15) return "widespread";
  if (errorRate >= 0.045) return "limited";
  return "none";
}

/**
 * Initial state for a fresh world. Timestamps are injectable so tests and the
 * demo are reproducible.
 */
export function createInitialWorldState(now: Date = new Date()): WorldState {
  return WorldStateSchema.parse({
    incidentId: "INC-1042",
    incidentSeverity: "low",
    systemStatus: "healthy",
    affectedServices: [],
    errorRate: 0.012,
    pendingAlerts: 1,
    customerImpact: "none",
    lastDeployTimestamp: new Date(now.getTime() - 22 * 60_000).toISOString(),
    deployFreeze: false,
    humanReviewQueue: 0,
    updatedAt: now.toISOString(),
  });
}

/** Compact, human-readable snapshot used in prompts, logs and trajectories. */
export function summarizeWorldState(state: WorldState): string {
  const services =
    state.affectedServices.length > 0 ? state.affectedServices.join(", ") : "none";
  return [
    `status=${state.systemStatus}`,
    `severity=${state.incidentSeverity}`,
    `errorRate=${state.errorRate.toFixed(3)}`,
    `impact=${state.customerImpact}`,
    `alerts=${state.pendingAlerts}`,
    `services=${services}`,
    `deployFreeze=${state.deployFreeze}`,
    `humanQueue=${state.humanReviewQueue}`,
  ].join(" ");
}

/** Returns a new state object with a fresh `updatedAt`. */
export function touchWorldState(state: WorldState, now: Date = new Date()): WorldState {
  return { ...state, updatedAt: now.toISOString() };
}
