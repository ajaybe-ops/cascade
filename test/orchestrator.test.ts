import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { guardrailsFromConfig, loadConfig } from "../src/config.js";
import { DecisionEngineClient } from "../src/decision-engine/client.js";
import { MockDecisionModel } from "../src/decision-engine/mock-model.js";
import { createDecisionEngineApp } from "../src/decision-engine/server.js";
import { createLogger } from "../src/logger.js";
import { executeTick } from "../src/orchestrator.js";
import { WorldSimulator } from "../src/world-model/simulator.js";
import { WorldModelStore } from "../src/world-model/store.js";
import { createInitialWorldState } from "../src/world-model/schema.js";
import { startApp, type RunningServer } from "./helpers.js";

describe("orchestrator tick", () => {
  let server: RunningServer;

  beforeAll(async () => {
    server = await startApp(
      createDecisionEngineApp({ mock: new MockDecisionModel() }),
    );
  });

  afterAll(async () => {
    await server.close();
  });

  it("closes the State -> Decision -> Action -> State loop", async () => {
    const store = new WorldModelStore(":memory:");
    store.initialize(createInitialWorldState());

    const result = await executeTick(1, {
      store,
      client: new DecisionEngineClient({
        baseUrl: server.url,
        model: "convaiinnovations/laya",
        maxRetries: 0,
      }),
      simulator: new WorldSimulator(42),
      guardrails: guardrailsFromConfig(loadConfig({})),
      logger: createLogger("silent", false),
    });

    expect(result.cascade.summary.calls).toBe(3);
    expect(result.after.updatedAt).toBeTruthy();
    expect(store.getSnapshot().revision).toBeGreaterThan(1);

    const transitions = store.recentTransitions(20);
    expect(transitions.some((transition) => transition.action === "environment_drift")).toBe(true);
    expect(transitions.some((transition) => transition.action === result.policy.action)).toBe(true);

    const runs = store.recentDecisionRuns(1);
    expect(runs).toHaveLength(1);
    expect(runs[0]?.finalAction).toBe(result.policy.action);
    expect(runs[0]?.trajectory).toMatchObject({
      summary: { calls: 3, questionCount: 7 },
    });

    const actions = store.recentActions(10);
    expect(actions.some((action) => action.action === result.policy.action)).toBe(true);

    store.close();
  });

  it("runs consecutive ticks without losing revisions", async () => {
    const store = new WorldModelStore(":memory:");
    store.initialize(createInitialWorldState());
    const deps = {
      store,
      client: new DecisionEngineClient({
        baseUrl: server.url,
        model: "convaiinnovations/laya",
        maxRetries: 0,
      }),
      simulator: new WorldSimulator(7),
      guardrails: guardrailsFromConfig(loadConfig({})),
      logger: createLogger("silent", false),
    };

    await executeTick(1, deps);
    await executeTick(2, deps);
    await executeTick(3, deps);

    const snapshot = store.getSnapshot();
    expect(snapshot.revision).toBeGreaterThanOrEqual(4);
    expect(store.recentDecisionRuns(5)).toHaveLength(3);
    store.close();
  });
});
