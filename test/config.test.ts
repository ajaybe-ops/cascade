import { describe, expect, it } from "vitest";
import { guardrailsFromConfig, loadConfig } from "../src/config.js";

describe("configuration", () => {
  it("treats a blank optional API key as not configured", () => {
    const config = loadConfig({ DECISION_ENGINE_API_KEY: "" });

    expect(config.DECISION_ENGINE_API_KEY).toBeUndefined();
    expect(config.TICK_INTERVAL_MS).toBe(3_000);
    expect(config.DATABASE_PATH).toBe("./data/cascade.db");
  });

  it("rejects a cadence that would hammer the decision engine", () => {
    expect(() => loadConfig({ TICK_INTERVAL_MS: "10" })).toThrow(
      /Invalid environment configuration/,
    );
  });

  it("derives guardrails from the same validated configuration", () => {
    const guardrails = guardrailsFromConfig(
      loadConfig({
        HUMAN_REVIEW_THRESHOLD: "0.75",
        MIN_ACTION_CONFIDENCE: "0.5",
        MIN_SAFETY_PROBABILITY: "0.65",
      }),
    );

    expect(guardrails).toMatchObject({
      humanReviewThreshold: 0.75,
      minActionConfidence: 0.5,
      minSafetyProbability: 0.65,
    });
  });
});
