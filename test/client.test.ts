import { describe, expect, it } from "vitest";
import {
  DecisionContractError,
  choiceQuestion,
  noulQuestion,
  type QuestionMap,
} from "../src/decision-engine/contracts.js";
import {
  DecisionEngineClient,
  DecisionEngineError,
} from "../src/decision-engine/client.js";
import { makeState } from "./helpers.js";

const questions = {
  department: choiceQuestion("Which team?", { billing: "Billing", technical: "Tech" }),
  urgent: noulQuestion("Is it urgent?"),
} satisfies QuestionMap;

function jsonResponse(body: unknown, status = 200, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", ...headers },
  });
}

function directEnvelope() {
  return {
    model: "test-model",
    answers: {
      department: {
        type: "choice",
        choice: "technical",
        probabilities: { billing: 0.25, technical: 0.75 },
        confidence: 0.75,
      },
      urgent: { type: "noul", noul: 0.9 },
    },
    usage: { input_tokens: 40, output_tokens: 4 },
    elapsedMs: 9,
  };
}

describe("DecisionEngineClient", () => {
  it("returns typed answers from a direct TypeSafe envelope", async () => {
    const client = new DecisionEngineClient({
      baseUrl: "http://engine.test",
      model: "test-model",
      fetchImpl: (async () => jsonResponse(directEnvelope())) as unknown as typeof fetch,
    });

    const result = await client.decide(makeState(), questions);
    expect(result.model).toBe("test-model");
    expect(result.answers.department.choice).toBe("technical");
    expect(result.answers.department.confidence).toBeCloseTo(0.75);
    expect(result.answers.urgent.noul).toBeCloseTo(0.9);
    expect(result.usage.inputTokens).toBe(40);
    expect(result.elapsedMs).toBe(9);
  });

  it("retries 429 responses using Retry-After", async () => {
    let calls = 0;
    const client = new DecisionEngineClient({
      baseUrl: "http://engine.test",
      model: "test-model",
      maxRetries: 1,
      fetchImpl: (async () => {
        calls += 1;
        if (calls === 1) {
          return jsonResponse({ code: 429, message: "slow down" }, 429, {
            "retry-after": "0",
          });
        }
        return jsonResponse(directEnvelope());
      }) as unknown as typeof fetch,
    });

    const result = await client.decide(makeState(), questions);
    expect(calls).toBe(2);
    expect(result.answers.urgent.noul).toBeCloseTo(0.9);
  });

  it("surfaces retryable upstream failures", async () => {
    const client = new DecisionEngineClient({
      baseUrl: "http://engine.test",
      model: "test-model",
      maxRetries: 0,
      fetchImpl: (async () => jsonResponse({ error: "down" }, 503)) as unknown as typeof fetch,
    });

    await expect(client.decide(makeState(), questions)).rejects.toMatchObject({
      name: "DecisionEngineError",
      options: { status: 503, retryable: true },
    });

    try {
      await client.decide(makeState(), questions);
    } catch (error) {
      expect(error).toBeInstanceOf(DecisionEngineError);
    }
  });

  it("rejects answers that violate the contract", async () => {
    const client = new DecisionEngineClient({
      baseUrl: "http://engine.test",
      model: "test-model",
      fetchImpl: (async () =>
        jsonResponse({
          model: "test-model",
          answers: {
            department: {
              type: "choice",
              choice: "sales",
              probabilities: { billing: 1, technical: 0 },
            },
            urgent: { type: "noul", noul: 0.5 },
          },
        })) as unknown as typeof fetch,
    });

    await expect(client.decide(makeState(), questions)).rejects.toBeInstanceOf(
      DecisionContractError,
    );
  });

  it("validates outgoing requests before making a network call", async () => {
    let called = false;
    const client = new DecisionEngineClient({
      baseUrl: "http://engine.test",
      model: "test-model",
      fetchImpl: (async () => {
        called = true;
        return jsonResponse(directEnvelope());
      }) as unknown as typeof fetch,
    });

    const tooMany = Object.fromEntries(
      Array.from({ length: 9 }, (_, index) => [`q${index}`, noulQuestion("?")]),
    ) as QuestionMap;

    await expect(client.decide(makeState(), tooMany)).rejects.toBeInstanceOf(
      DecisionContractError,
    );
    expect(called).toBe(false);
  });
});
