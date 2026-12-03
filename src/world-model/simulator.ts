import {
  WorldStateSchema,
  customerImpactForErrorRate,
  systemStatusForErrorRate,
  type Service,
  type WorldState,
} from "./schema.js";

/**
 * Deterministic environment dynamics for the demo.
 *
 * In a real system this would be replaced by telemetry ingestion (Prometheus,
 * CloudWatch, incident webhooks...). The orchestrator does not care: it only
 * needs a validated WorldState. Keeping the simulator separate makes it clear
 * that the decision layer never invents facts about the world.
 */

export interface SimulationResult {
  state: WorldState;
  events: string[];
}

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

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value));

function addService(services: Service[], service: Service): void {
  if (!services.includes(service)) services.push(service);
}

export class WorldSimulator {
  private readonly random: () => number;
  private readonly now: () => Date;

  constructor(seed: number, options: { now?: () => Date } = {}) {
    this.random = mulberry32(seed);
    this.now = options.now ?? (() => new Date());
  }

  simulate(current: WorldState, tick: number): SimulationResult {
    const events: string[] = [];
    const now = this.now();
    let errorRate = current.errorRate;
    let alerts = current.pendingAlerts;
    let lastDeployTimestamp = current.lastDeployTimestamp;
    const deployFreeze = current.deployFreeze;
    const services = [...current.affectedServices];

    // A new production deploy lands roughly every seven ticks unless frozen.
    if (tick > 0 && tick % 7 === 0 && !deployFreeze) {
      lastDeployTimestamp = now.toISOString();
      errorRate += 0.035;
      alerts += 1;
      events.push("new production deploy landed");
    }

    // Mean reversion + pressure + occasional incident shock.
    const shock = this.random() < 0.18 ? 0.025 : 0;
    errorRate = errorRate * 0.985 + 0.006 + shock - (deployFreeze ? 0.01 : 0);
    errorRate = clamp01(Number(errorRate.toFixed(4)));

    if (errorRate > 0.045) {
      alerts += 1 + (this.random() < 0.35 ? 1 : 0);
    } else {
      alerts -= 1;
    }
    alerts = Math.max(0, Math.min(50, alerts));

    if (errorRate > 0.05) addService(services, "checkout");
    if (errorRate > 0.1) addService(services, "api-gateway");
    if (errorRate > 0.15) addService(services, "payments");
    if (errorRate < 0.03) services.length = 0;

    if (shock > 0) events.push("incident shock increased the error rate");
    if (deployFreeze) events.push("deploy freeze is dampening new failures");

    const state = WorldStateSchema.parse({
      ...current,
      systemStatus: systemStatusForErrorRate(errorRate),
      errorRate,
      pendingAlerts: alerts,
      affectedServices: services,
      customerImpact: customerImpactForErrorRate(errorRate),
      lastDeployTimestamp,
      updatedAt: now.toISOString(),
    });

    return { state, events };
  }
}
