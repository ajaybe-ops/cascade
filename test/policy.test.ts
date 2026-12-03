import { describe, expect, it } from "vitest";
import type { GuardrailConfig } from "../src/config.js";
import {
  decidePolicy,
  reconcileSeverity,
  type PolicyInput,
} from "../src/policy.js";
import type { ActionName } from "../src/world-model/actions.js";
import { makeState, makeSummary } from "./helpers.js";

const guardrails: GuardrailConfig = {
  humanReviewThreshold: 0.8,
  minActionConfidence: 0.5,
  minSafetyProbability: 0.6,
  criticalSeverityScore: 0.7,
  actionCooldownTicks: 2,
  highRiskCooldownTicks: 4,
};

function input(
  summaryOverrides: Parameters<typeof makeSummary>[0] = {},
  lastTicks: Partial<Record<ActionName, number>> = {},
): PolicyInput {
  return {
    state: makeState(),
    summary: makeSummary(summaryOverrides),
    guardrails,
    currentTick: 10,
    lastExecutedTick: (action) => lastTicks[action] ?? null,
  };
}

describe("deterministic policy", () => {
  it("executes a safe, confident action", () => {
    const outcome = decidePolicy(input({ nextAction: "scale_out" }));
    expect(outcome.mode).toBe("execute");
    expect(outcome.action).toBe("scale_out");
    expect(outcome.requiresReview).toBe(false);
    expect(outcome.blockedHighRisk).toBe(false);
  });

  it("pages a human while still allowing a safe, confident high-risk action", () => {
    const outcome = decidePolicy(
      input({ needsHuman: 0.93, nextAction: "rollback_deploy", safetyProbability: 0.9 }),
    );
    expect(outcome.action).toBe("rollback_deploy");
    expect(outcome.humanEscalation).toBe(true);
    expect(outcome.queueHumanReview).toBe(true);
    expect(outcome.blockedHighRisk).toBe(false);
    expect(outcome.mode).toBe("execute");
  });

  it("blocks a high-risk action under human takeover when safety is low", () => {
    const outcome = decidePolicy(
      input({ needsHuman: 0.93, nextAction: "rollback_deploy", safetyProbability: 0.3 }),
    );
    expect(outcome.action).toBe("monitor");
    expect(outcome.blockedHighRisk).toBe(true);
    expect(outcome.queueHumanReview).toBe(true);
  });

  it("applies the stricter confidence floor to high-risk actions", () => {
    const outcome = decidePolicy(
      input({ nextAction: "rollback_deploy", actionConfidence: 0.45, safetyProbability: 0.9 }),
    );
    expect(outcome.lowConfidence).toBe(true);
    expect(outcome.action).toBe("observe");
  });

  it("still escalates but allows safe mitigation during a human takeover", () => {
    const outcome = decidePolicy(
      input({ needsHuman: 0.93, nextAction: "scale_out" }),
    );
    expect(outcome.action).toBe("scale_out");
    expect(outcome.humanEscalation).toBe(true);
    expect(outcome.queueHumanReview).toBe(true);
    expect(outcome.blockedHighRisk).toBe(false);
  });

  it("blocks high-risk actions when the safety probability is low", () => {
    const outcome = decidePolicy(
      input({ needsHuman: 0.2, nextAction: "restart_service", safetyProbability: 0.3 }),
    );
    expect(outcome.action).toBe("monitor");
    expect(outcome.safetyBlocked).toBe(true);
    expect(outcome.blockedHighRisk).toBe(true);
  });

  it("falls back to observe on low action confidence", () => {
    const outcome = decidePolicy(
      input({ nextAction: "scale_out", actionConfidence: 0.2 }),
    );
    expect(outcome.action).toBe("observe");
    expect(outcome.lowConfidence).toBe(true);
    expect(outcome.requiresReview).toBe(true);
  });

  it("does not treat observe as a cool-down action against itself", () => {
    const outcome = decidePolicy(
      input(
        { nextAction: "observe", actionConfidence: 0.9 },
        { observe: 9 },
      ),
    );
    expect(outcome.cooldownBlocked).toBe(false);
    expect(outcome.action).toBe("observe");
    expect(outcome.mode).toBe("execute");
  });

  it("enforces cooldowns for repeated high-risk actions", () => {
    const outcome = decidePolicy(
      input(
        { nextAction: "rollback_deploy", actionConfidence: 0.9, safetyProbability: 0.9 },
        { rollback_deploy: 8 },
      ),
    );
    expect(outcome.cooldownBlocked).toBe(true);
    expect(outcome.action).toBe("observe");
  });

  it("does not double-queue when the chosen action is page_oncall", () => {
    const outcome = decidePolicy(
      input({ needsHuman: 0.95, nextAction: "page_oncall" }),
    );
    expect(outcome.action).toBe("page_oncall");
    expect(outcome.humanEscalation).toBe(true);
    expect(outcome.queueHumanReview).toBe(false);
  });

  it("does not re-page while the page cooldown is active", () => {
    const outcome = decidePolicy(
      input({ needsHuman: 0.95, nextAction: "page_oncall" }, { page_oncall: 9 }),
    );
    expect(outcome.humanEscalation).toBe(false);
    expect(outcome.action).toBe("observe");
  });

  it("falls back safely on an unknown action name", () => {
    const outcome = decidePolicy(input({ nextAction: "delete_production" }));
    expect(outcome.action).toBe("observe");
    expect(outcome.mode).toBe("review");
  });
});

describe("severity reconciliation", () => {
  it("promotes a score above the normalized critical threshold", () => {
    const result = reconcileSeverity("low", 3, 4, 0.7);
    expect(result.severity).toBe("critical");
    expect(result.direction).toBe("upgrade");
    expect(result.normalizedScore).toBe(1);
  });

  it("keeps critical during a modest recovery (hysteresis)", () => {
    const result = reconcileSeverity("critical", 1.2, 4, 0.7);
    expect(result.severity).toBe("critical");
    expect(result.changed).toBe(false);
  });

  it("downgrades only with strong evidence", () => {
    const result = reconcileSeverity("high", 0.3, 4, 0.7);
    expect(result.severity).toBe("low");
    expect(result.direction).toBe("downgrade");
  });

  it("upgrades medium to high around the midpoint", () => {
    const result = reconcileSeverity("medium", 1.6, 4, 0.7);
    expect(result.severity).toBe("high");
    expect(result.direction).toBe("upgrade");
  });
});
