import { describe, expect, it } from "vitest";
import {
  DecisionContractError,
  DecisionRequestSchema,
  assertRequestSize,
  choiceQuestion,
  noulQuestion,
  normalizeAnswers,
  parseDecisionEnvelope,
  scoreQuestion,
  type QuestionMap,
} from "../src/decision-engine/contracts.js";

describe("TypeSafe contract", () => {
  it("rejects a Choice with fewer than two options", () => {
    expect(() => choiceQuestion("Pick one", { only: "one" })).toThrow();
  });

  it("rejects a Score outside the 2..10 level range", () => {
    expect(() => scoreQuestion("Rate it", ["only"])).toThrow();
    expect(() =>
      scoreQuestion("Rate it", ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"]),
    ).toThrow();
  });

  it("enforces the eight-question request limit", () => {
    const questions = Object.fromEntries(
      Array.from({ length: 9 }, (_, index) => [
        `q${index}`,
        noulQuestion("Is this true?"),
      ]),
    ) as QuestionMap;

    const result = DecisionRequestSchema.safeParse({
      model: "typesafe/jev-1.14",
      state: { hello: "world" },
      questions,
    });

    expect(result.success).toBe(false);
  });

  it("normalizes choice confidence when the upstream omits it", () => {
    const questions = {
      department: choiceQuestion("Which team?", { billing: "Billing", technical: "Tech" }),
    } satisfies QuestionMap;

    const answers = normalizeAnswers(questions, {
      department: {
        type: "choice",
        choice: "billing",
        probabilities: { billing: 0.8, technical: 0.2 },
      },
    });

    expect(answers.department.choice).toBe("billing");
    expect(answers.department.confidence).toBeCloseTo(0.8);
    expect(answers.department.probabilities.billing).toBeCloseTo(0.8);
  });

  it("fills the score legend from criteria and normalizes probabilities", () => {
    const questions = {
      severity: scoreQuestion("Severity?", ["Low", "Medium", "High"]),
    } satisfies QuestionMap;

    const answers = normalizeAnswers(questions, {
      severity: {
        type: "score",
        score: 1.05,
        probabilities: { "0": 0, "1": 0.95, "2": 0.05 },
      },
    });

    expect(answers.severity.legend).toEqual({
      "0": "Low",
      "1": "Medium",
      "2": "High",
    });
    expect(answers.severity.score).toBeCloseTo(1.05);
    expect(answers.severity.confidence).toBeCloseTo(0.95);
  });

  it("rejects a choice outside the criteria", () => {
    const questions = {
      department: choiceQuestion("Which team?", { billing: "Billing", technical: "Tech" }),
    } satisfies QuestionMap;

    expect(() =>
      normalizeAnswers(questions, {
        department: {
          type: "choice",
          choice: "sales",
          probabilities: { billing: 0.5, technical: 0.5 },
        },
      }),
    ).toThrow(DecisionContractError);
  });

  it("rejects an answer whose type does not match the question", () => {
    const questions = {
      needs_human: noulQuestion("Needs a human?"),
    } satisfies QuestionMap;

    expect(() =>
      normalizeAnswers(questions, {
        needs_human: {
          type: "choice",
          choice: "yes",
          probabilities: { yes: 1 },
        },
      }),
    ).toThrow(/is noul but the answer is choice/);
  });

  it("parses both the Jev envelope and the direct TypeSafe envelope", () => {
    const jev = parseDecisionEnvelope({
      code: 0,
      message: "ok",
      data: {
        result: {
          model: "convaiinnovations/laya",
          answers: { needs_human: { type: "noul", noul: 0.9 } },
          usage: { input_tokens: 100, output_tokens: 2 },
          elapsedMs: 12,
        },
        creditsUsed: 1,
      },
    });
    expect(jev.core.answers.needs_human).toEqual({ type: "noul", noul: 0.9 });
    expect(jev.creditsUsed).toBe(1);

    const direct = parseDecisionEnvelope({
      model: "typesafe/jev-1.14",
      answers: { needs_human: { type: "noul", noul: 0.2 } },
      usage: { input_tokens: 50, output_tokens: 1 },
    });
    expect(direct.core.answers.needs_human).toEqual({ type: "noul", noul: 0.2 });
  });

  it("rejects a non-zero Jev response code", () => {
    expect(() =>
      parseDecisionEnvelope({ code: 422, message: "bad request", data: {} }),
    ).toThrow(/code 422/);
  });

  it("enforces the 32 KiB request ceiling", () => {
    expect(() => assertRequestSize({ state: "x".repeat(33 * 1024) })).toThrow(
      /exceeding/,
    );
  });
});
