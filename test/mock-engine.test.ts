import request from "supertest";
import { describe, expect, it } from "vitest";
import {
  choiceQuestion,
  noulQuestion,
  normalizeAnswers,
  parseDecisionEnvelope,
  scoreQuestion,
  type QuestionMap,
} from "../src/decision-engine/contracts.js";
import { MockDecisionModel } from "../src/decision-engine/mock-model.js";
import { createDecisionEngineApp } from "../src/decision-engine/server.js";
import { criticalState, makeState } from "./helpers.js";

function app() {
  return createDecisionEngineApp({
    model: "convaiinnovations/laya",
    mock: new MockDecisionModel(),
  });
}

const questions = {
  needs_human: noulQuestion("Does this incident need immediate human escalation?"),
  severity_level: scoreQuestion("Rate severity", ["Low", "Medium", "High", "Critical"]),
  next_action: choiceQuestion("What should happen next?", {
    page_oncall: "Page the human incident commander.",
    rollback_deploy: "Roll back the latest deploy.",
    scale_out: "Add capacity.",
  }),
} satisfies QuestionMap;

describe("mock decision engine", () => {
  it("serves health and the advertised model", async () => {
    const health = await request(app()).get("/healthz");
    expect(health.status).toBe(200);
    expect(health.body.status).toBe("ok");
    expect(health.body.provider).toBe("mock-laya");

    const models = await request(app()).get("/v1/models");
    expect(models.status).toBe(200);
    expect(models.body.data[0].id).toBe("convaiinnovations/laya");
  });

  it("returns a typed Jev envelope with usage and latency", async () => {
    const response = await request(app())
      .post("/v1/systemone")
      .send({
        model: "convaiinnovations/laya",
        state: criticalState(),
        questions,
      });

    expect(response.status).toBe(200);
    expect(response.headers["x-cascade-engine"]).toBe("mock-laya");

    const { core, creditsUsed } = parseDecisionEnvelope(response.body);
    expect(core.elapsedMs).toBeGreaterThan(0);
    expect(core.usage?.input_tokens).toBeGreaterThan(0);
    expect(creditsUsed).toBe(1);

    const answers = normalizeAnswers(questions, core.answers);
    expect(answers.needs_human.noul).toBeGreaterThan(0.8);
    expect(answers.severity_level.score).toBeGreaterThan(2.4);
    expect(answers.next_action.choice).toBe("page_oncall");
    expect(
      Object.values(answers.next_action.probabilities).reduce(
        (sum, probability) => sum + probability,
        0,
      ),
    ).toBeCloseTo(1);
  });

  it("raises the human probability when the error rate is above 5%", async () => {
    const response = await request(app())
      .post("/v1/systemone")
      .send({
        model: "convaiinnovations/laya",
        state: makeState({
          errorRate: 0.08,
          systemStatus: "degraded",
          customerImpact: "limited",
        }),
        questions: {
          needs_human: noulQuestion("Does this incident need immediate human escalation?"),
        },
      });

    const { core } = parseDecisionEnvelope(response.body);
    const answers = normalizeAnswers(
      {
        needs_human: noulQuestion("Does this incident need immediate human escalation?"),
      },
      core.answers,
    );
    expect(answers.needs_human.noul).toBeGreaterThan(0.8);
  });

  it("rejects state that does not match the world model", async () => {
    const response = await request(app())
      .post("/v1/systemone")
      .send({
        model: "convaiinnovations/laya",
        state: { ...criticalState(), errorRate: 42 },
        questions,
      });

    expect(response.status).toBe(422);
    expect(response.body.code).toBe(422);
  });

  it("rejects malformed requests", async () => {
    const response = await request(app())
      .post("/v1/systemone")
      .send({ model: "convaiinnovations/laya", state: makeState() });

    expect(response.status).toBe(422);
  });

  it("enforces the optional bearer token", async () => {
    const secured = createDecisionEngineApp({
      apiKey: "secret",
      mock: new MockDecisionModel(),
    });

    const unauthorized = await request(secured)
      .post("/v1/systemone")
      .send({ model: "m", state: makeState(), questions });
    expect(unauthorized.status).toBe(401);

    const authorized = await request(secured)
      .post("/v1/systemone")
      .set("authorization", "Bearer secret")
      .send({ model: "m", state: makeState(), questions });
    expect(authorized.status).toBe(200);
  });

  it("returns 404 for unknown routes", async () => {
    const response = await request(app()).get("/nope");
    expect(response.status).toBe(404);
  });
});
