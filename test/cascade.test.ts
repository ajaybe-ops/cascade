import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  fineActionOptions,
  runCascade,
} from "../src/decision-engine/cascade.js";
import { DecisionEngineClient } from "../src/decision-engine/client.js";
import { MockDecisionModel } from "../src/decision-engine/mock-model.js";
import { createDecisionEngineApp } from "../src/decision-engine/server.js";
import { criticalState, startApp, type RunningServer } from "./helpers.js";

describe("coarse-to-fine cascade", () => {
  let server: RunningServer;
  let client: DecisionEngineClient;

  beforeAll(async () => {
    server = await startApp(
      createDecisionEngineApp({ mock: new MockDecisionModel() }),
    );
    client = new DecisionEngineClient({
      baseUrl: server.url,
      model: "convaiinnovations/laya",
      maxRetries: 0,
    });
  });

  afterAll(async () => {
    await server.close();
  });

  it("refines a critical incident in three typed calls", async () => {
    const state = criticalState();
    const run = await runCascade(client, state, {
      tick: 4,
      stateRevision: 7,
    });

    expect(run.tick).toBe(4);
    expect(run.stateRevision).toBe(7);
    expect(run.summary.calls).toBe(3);
    expect(run.summary.questionCount).toBe(7);
    expect(run.summary.needsHuman).toBeGreaterThan(0.8);
    expect(run.summary.severityNormalized).toBeGreaterThan(0.7);
    expect(run.summary.severityLabel).toBe("Critical");
    expect(run.summary.creditsUsed).toBe(3);
    expect(run.summary.usage.inputTokens).toBeGreaterThan(0);

    expect(run.levels.l0.name).toBe("sketch");
    expect(run.levels.l1.name).toBe("refine");
    expect(run.levels.l2.name).toBe("act");

    const offered = fineActionOptions(run).map((option) => option.name);
    expect(offered).toContain(run.summary.nextAction);
    expect(offered).toContain("page_oncall");
    expect(offered).not.toContain("close_incident");
  });

  it("prunes the fine action space from the coarse posture", async () => {
    const state = criticalState({
      incidentSeverity: "low",
      systemStatus: "healthy",
      errorRate: 0.008,
      pendingAlerts: 0,
      customerImpact: "none",
      affectedServices: [],
    });

    const run = await runCascade(client, state, {
      tick: 1,
      stateRevision: 1,
    });

    const question = run.levels.l2.questions.next_action;
    expect(question?.type).toBe("choice");
    if (question?.type === "choice") {
      expect(Object.keys(question.criteria)).not.toContain("page_oncall");
      expect(Object.keys(question.criteria)).toContain("observe");
    }
    expect(run.summary.posture).toBe("monitor");
  });

  it("keeps every request within the hosted API's eight-question limit", async () => {
    const run = await runCascade(client, criticalState(), {
      tick: 2,
      stateRevision: 2,
    });

    for (const level of Object.values(run.levels)) {
      expect(Object.keys(level.questions).length).toBeLessThanOrEqual(8);
    }
  });
});
