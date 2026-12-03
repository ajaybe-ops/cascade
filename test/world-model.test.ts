import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WorldModelStore } from "../src/world-model/store.js";
import {
  WorldStateSchema,
  createInitialWorldState,
} from "../src/world-model/schema.js";
import { makeState } from "./helpers.js";

describe("World model schema", () => {
  it("accepts the initial state", () => {
    expect(WorldStateSchema.safeParse(createInitialWorldState()).success).toBe(true);
  });

  it("rejects out-of-range telemetry", () => {
    const base = createInitialWorldState();
    expect(
      WorldStateSchema.safeParse({ ...base, errorRate: 1.5 }).success,
    ).toBe(false);
    expect(
      WorldStateSchema.safeParse({ ...base, pendingAlerts: -1 }).success,
    ).toBe(false);
  });

  it("rejects unknown fields", () => {
    const result = WorldStateSchema.safeParse({ ...makeState(), surprise: true });
    expect(result.success).toBe(false);
  });

  it("rejects duplicate affected services", () => {
    const base = createInitialWorldState();
    expect(
      WorldStateSchema.safeParse({
        ...base,
        affectedServices: ["checkout", "checkout"],
      }).success,
    ).toBe(false);
  });

  it("rejects invalid ISO timestamps", () => {
    const base = createInitialWorldState();
    expect(
      WorldStateSchema.safeParse({
        ...base,
        lastDeployTimestamp: "yesterday",
      }).success,
    ).toBe(false);
  });
});

describe("WorldModelStore", () => {
  it("increments revisions and appends transitions atomically", () => {
    const store = new WorldModelStore(":memory:");
    const initial = store.initialize(makeState({ errorRate: 0.02 }));
    expect(initial.revision).toBe(1);

    const next = store.setState(
      { ...initial.state, errorRate: 0.1, updatedAt: new Date().toISOString() },
      { tick: 1, action: "test", reason: "unit test" },
    );

    expect(next.revision).toBe(2);
    expect(next.state.errorRate).toBe(0.1);

    const transitions = store.recentTransitions(1);
    expect(transitions).toHaveLength(1);
    expect(transitions[0]?.action).toBe("test");
    expect(transitions[0]?.before.errorRate).toBe(0.02);
    expect(transitions[0]?.after.errorRate).toBe(0.1);
    store.close();
  });

  it("persists state and history across reopen", () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "cascade-store-"));
    const databasePath = path.join(directory, "world.db");

    const first = new WorldModelStore(databasePath);
    first.initialize(makeState({ errorRate: 0.01 }));
    first.setState(
      { ...first.getState(), errorRate: 0.07, updatedAt: new Date().toISOString() },
      { tick: 1, action: "drift", reason: "test" },
    );
    first.recordDecisionRun({
      tick: 1,
      stateRevision: 2,
      trajectory: { hello: "world" },
      finalAction: "monitor",
    });
    first.close();

    const second = new WorldModelStore(databasePath);
    expect(second.getState().errorRate).toBe(0.07);
    expect(second.recentTransitions(5)).toHaveLength(1);
    expect(second.recentDecisionRuns(5)[0]?.trajectory).toEqual({ hello: "world" });
    second.close();

    fs.rmSync(directory, { recursive: true, force: true });
  });

  it("only counts executed actions for cooldowns", () => {
    const store = new WorldModelStore(":memory:");
    store.initialize(makeState());

    store.recordAction({
      tick: 2,
      action: "rollback_deploy",
      mode: "review",
      reason: "blocked",
    });
    expect(store.lastExecutedActionTick("rollback_deploy")).toBeNull();

    store.recordAction({
      tick: 3,
      action: "rollback_deploy",
      mode: "execute",
      reason: "allowed",
    });
    expect(store.lastExecutedActionTick("rollback_deploy")).toBe(3);
    store.close();
  });

  it("resets the world and clears history", () => {
    const store = new WorldModelStore(":memory:");
    store.initialize(makeState());
    store.setState(
      { ...store.getState(), errorRate: 0.2, updatedAt: new Date().toISOString() },
      { tick: 1, action: "test", reason: "test" },
    );

    const reset = store.reset(makeState({ errorRate: 0.001 }));
    expect(reset.revision).toBe(1);
    expect(reset.state.errorRate).toBe(0.001);
    expect(store.recentTransitions(10)).toHaveLength(0);
    store.close();
  });
});
