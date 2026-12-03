import { once } from "node:events";
import type { AddressInfo } from "node:net";
import type { Express } from "express";
import {
  WorldStateSchema,
  createInitialWorldState,
  type WorldState,
} from "../src/world-model/schema.js";
import type { CascadeSummary } from "../src/decision-engine/cascade.js";

export interface RunningServer {
  url: string;
  close: () => Promise<void>;
}

export async function startApp(app: Express): Promise<RunningServer> {
  const server = app.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address();
  if (!address || typeof address === "string") {
    throw new Error("Could not determine test server port");
  }

  return {
    url: `http://127.0.0.1:${(address as AddressInfo).port}`,
    close: () =>
      new Promise((resolve, reject) => {
        server.close((error) => (error ? reject(error) : resolve()));
      }),
  };
}

export function makeState(overrides: Partial<WorldState> = {}): WorldState {
  return WorldStateSchema.parse({
    ...createInitialWorldState(),
    ...overrides,
  });
}

export function criticalState(overrides: Partial<WorldState> = {}): WorldState {
  return makeState({
    incidentSeverity: "critical",
    systemStatus: "outage",
    errorRate: 0.22,
    pendingAlerts: 9,
    customerImpact: "widespread",
    affectedServices: ["checkout", "api-gateway", "payments"],
    ...overrides,
  });
}

export function makeSummary(overrides: Partial<CascadeSummary> = {}): CascadeSummary {
  return {
    situation: "degrading",
    posture: "mitigate",
    customerRisk: 0.7,
    severityScore: 2.1,
    severityNormalized: 0.7,
    severityLabel: "High",
    severityLevelCount: 4,
    needsHuman: 0.4,
    nextAction: "scale_out",
    actionConfidence: 0.7,
    safetyProbability: 0.8,
    postureEntropy: 0.6,
    actionEntropy: 0.4,
    uncertaintyReduction: 0.2,
    calls: 3,
    questionCount: 7,
    totalElapsedMs: 30,
    wallClockMs: 35,
    usage: { inputTokens: 100, outputTokens: 20 },
    creditsUsed: 3,
    ...overrides,
  };
}
