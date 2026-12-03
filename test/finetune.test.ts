import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import request from "supertest";
import { describe, expect, it } from "vitest";
import {
  choiceQuestion,
  noulQuestion,
  scoreQuestion,
  type AnswersFor,
  type QuestionMap,
} from "../src/decision-engine/contracts.js";
import { LayaClient } from "../src/decision-engine/laya-client.js";
import { MockDecisionClient } from "../src/decision-engine/mock-client.js";
import { MockDecisionModel } from "../src/decision-engine/mock-model.js";
import { createDecisionEngineApp } from "../src/decision-engine/server.js";
import {
  exportFinetuneData,
  generateSyntheticRecords,
} from "../src/finetune/export.js";
import { readJsonl, splitRecords } from "../src/finetune/io.js";
import {
  actionConsistency,
  binaryEce,
  choiceAccuracy,
  scoreMae,
} from "../src/finetune/metrics.js";
import {
  TrainingRecordSchema,
  labelsFromAnswers,
} from "../src/finetune/schema.js";
import { criticalState } from "./helpers.js";

const questions = {
  needs_human: noulQuestion("Does this incident need immediate human escalation?"),
  severity_level: scoreQuestion("Rate severity", ["Low", "Medium", "High", "Critical"]),
  next_action: choiceQuestion("What should happen next?", {
    page_oncall: "Page the human incident commander.",
    rollback_deploy: "Roll back the latest deploy.",
    scale_out: "Add capacity.",
  }),
} satisfies QuestionMap;

function mockAnswers() {
  return new MockDecisionModel().answer(criticalState(), questions);
}

describe("fine-tuning labels", () => {
  it("maps typed answers into Laya expected/gold labels", () => {
    const answers = {
      needs_human: { type: "noul", noul: 0.7 },
      severity_level: {
        type: "score",
        score: 1.5,
        legend: { "0": "Low", "1": "Medium", "2": "High", "3": "Critical" },
        probabilities: { "0": 0.1, "1": 0.4, "2": 0.5, "3": 0 },
        confidence: 0.5,
      },
      next_action: {
        type: "choice",
        choice: "scale_out",
        probabilities: { page_oncall: 0.1, rollback_deploy: 0.2, scale_out: 0.7 },
        confidence: 0.7,
      },
    } satisfies AnswersFor<typeof questions>;

    const labels = labelsFromAnswers(questions, answers);

    expect(labels.expected).toEqual({
      needs_human: true,
      severity_level: 1.5,
      next_action: "scale_out",
    });
    expect(labels.gold.needs_human?.probabilities).toEqual({
      false: 0.3,
      true: 0.7,
    });
    expect(labels.gold.severity_level?.probabilities["2"]).toBeCloseTo(0.5);
  });
});

describe("fine-tuning export", () => {
  it("generates schema-valid synthetic teacher records at every level", () => {
    const records = generateSyntheticRecords(6, 11);

    expect(records).toHaveLength(18);
    expect(new Set(records.map((record) => record.level))).toEqual(
      new Set(["sketch", "refine", "act"]),
    );

    for (const record of records) {
      expect(() => TrainingRecordSchema.parse(record)).not.toThrow();
      expect(record.source).toBe("synthetic");
      expect(record.metadata.teacher).toBe("mock");
      expect(Object.keys(record.expected).length).toBeGreaterThan(0);
    }
  });

  it("splits by state group so no state leaks into validation", () => {
    const records = generateSyntheticRecords(20, 5);
    const split = splitRecords(records, { valFraction: 0.2, seed: 5 });

    const trainGroups = new Set(split.train.map((record) => record.metadata.groupId));
    const valGroups = new Set(split.val.map((record) => record.metadata.groupId));

    expect(split.train.length + split.val.length).toBe(records.length);
    expect(split.valGroups).toBe(4);
    for (const group of valGroups) {
      expect(trainGroups.has(group)).toBe(false);
    }
  });

  it("writes a train/val JSONL split and a manifest", () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "cascade-finetune-"));

    try {
      const result = exportFinetuneData({
        databasePath: ":memory:",
        outputDir: directory,
        syntheticStates: 5,
        seed: 3,
        now: () => new Date("2026-01-01T00:00:00.000Z"),
      });

      expect(result.manifest.synthetic.states).toBe(5);
      expect(result.manifest.split.trainRecords + result.manifest.split.valRecords).toBe(15);

      const train = readJsonl(path.join(directory, "cascade-train.jsonl"));
      const val = readJsonl(path.join(directory, "cascade-val.jsonl"));
      expect(train.length + val.length).toBe(15);
      expect(fs.existsSync(path.join(directory, "manifest.json"))).toBe(true);

      const manifest = JSON.parse(
        fs.readFileSync(path.join(directory, "manifest.json"), "utf8"),
      ) as { generatedAt: string; synthetic: { states: number } };
      expect(manifest.generatedAt).toBe("2026-01-01T00:00:00.000Z");
      expect(manifest.synthetic.states).toBe(5);
    } finally {
      fs.rmSync(directory, { recursive: true, force: true });
    }
  });
});

describe("Laya client", () => {
  it("calls an OpenAI-compatible endpoint with a JSON schema and normalizes answers", async () => {
    let requestBody: Record<string, unknown> | undefined;
    const fetchImpl = (async (_input: string | URL | Request, init?: RequestInit) => {
      requestBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
      return new Response(
        JSON.stringify({
          choices: [
            {
              message: {
                content: JSON.stringify({
                  answers: {
                    needs_human: { type: "noul", noul: 0.8 },
                    severity_level: {
                      type: "score",
                      score: 2,
                      probabilities: { "0": 0, "1": 0.1, "2": 0.8, "3": 0.1 },
                    },
                    next_action: {
                      type: "choice",
                      choice: "page_oncall",
                      probabilities: {
                        page_oncall: 0.8,
                        rollback_deploy: 0.1,
                        scale_out: 0.1,
                      },
                    },
                  },
                }),
              },
            },
          ],
          usage: { prompt_tokens: 42, completion_tokens: 12 },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }) as typeof fetch;

    const client = new LayaClient({
      baseUrl: "http://laya.test",
      protocol: "openai",
      fetchImpl,
    });

    const result = await client.decide(criticalState(), questions);

    expect(result.answers.next_action.choice).toBe("page_oncall");
    expect(result.answers.severity_level.score).toBe(2);
    expect(result.answers.needs_human.noul).toBe(0.8);
    expect(result.usage.inputTokens).toBe(42);
    expect(result.usage.outputTokens).toBe(12);

    const format = requestBody?.response_format as
      | { type: string; json_schema: { strict: boolean } }
      | undefined;
    expect(format?.type).toBe("json_schema");
    expect(format?.json_schema.strict).toBe(true);
  });

  it("falls back from the OpenAI path to the native endpoint in auto mode", async () => {
    const answers = mockAnswers();
    const seen: string[] = [];

    const fetchImpl = (async (input: string | URL | Request) => {
      const url = String(input);
      seen.push(url);
      if (url.endsWith("/v1/chat/completions")) {
        return new Response("not found", { status: 404 });
      }
      return new Response(
        JSON.stringify({
          code: 0,
          message: "ok",
          data: {
            result: {
              model: "laya-native",
              answers,
              usage: { input_tokens: 12, output_tokens: 3 },
              elapsedMs: 4,
            },
          },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }) as typeof fetch;

    const client = new LayaClient({
      baseUrl: "http://laya.test",
      protocol: "auto",
      fetchImpl,
    });

    const result = await client.decide(criticalState(), questions);

    expect(seen).toEqual([
      "http://laya.test/v1/chat/completions",
      "http://laya.test/v1/systemone",
    ]);
    expect(result.model).toBe("laya-native");
    expect(result.answers.next_action.choice).toBe(answers.next_action.choice);
  });
});

describe("decision engine adapter wiring", () => {
  it("proxies /v1/systemone to an injected client and reports the provider", async () => {
    const app = createDecisionEngineApp({
      model: "convaiinnovations/laya",
      decisionClient: new MockDecisionClient(new MockDecisionModel(), "laya-test"),
      adapterPath: "./finetune-output/cascade-laya",
    });

    const response = await request(app)
      .post("/v1/systemone")
      .send({
        model: "convaiinnovations/laya",
        state: criticalState(),
        questions,
      });

    expect(response.status).toBe(200);
    expect(response.headers["x-cascade-engine"]).toBe("laya");
    expect(response.body.data.result.model).toBe("laya-test");
    expect(response.body.data.result.answers.next_action.choice).toBe(
      mockAnswers().next_action.choice,
    );

    const health = await request(app).get("/healthz");
    expect(health.body.provider).toBe("laya");
    expect(health.body.adapter).toBe("./finetune-output/cascade-laya");
  });
});

describe("evaluation metrics", () => {
  it("scores choice accuracy, score error, calibration and action agreement", () => {
    expect(
      choiceAccuracy([
        { expected: "a", predicted: "a" },
        { expected: "a", predicted: "b" },
      ]),
    ).toBe(0.5);

    expect(
      scoreMae([
        { expected: 1, predicted: 1.5 },
        { expected: 2, predicted: 2 },
      ]),
    ).toBe(0.25);

    expect(
      binaryEce([
        { expected: true, probability: 1 },
        { expected: false, probability: 0 },
      ]).ece,
    ).toBe(0);

    expect(
      binaryEce([{ expected: false, probability: 0.9 }]).ece,
    ).toBeGreaterThan(0.5);

    expect(
      actionConsistency([
        { reference: "observe", predicted: "observe" },
        { reference: "observe", predicted: "monitor" },
      ]),
    ).toBe(0.5);
  });
});
