import "dotenv/config";
import path from "node:path";
import { pathToFileURL } from "node:url";
import express, { type Express, type NextFunction, type Request, type Response } from "express";
import type { Logger } from "pino";
import { z } from "zod";
import { loadConfig } from "../config.js";
import { createLogger } from "../logger.js";
import { WorldStateSchema } from "../world-model/schema.js";
import {
  DecisionRequestSchema,
  estimateTokens,
} from "./contracts.js";
import { MockDecisionModel } from "./mock-model.js";

/**
 * Local Decision Engine — a stand-in for a local Laya / TypeSafe deployment.
 *
 * Contract: POST /v1/systemone  (identical request/response shape to Jev)
 *
 * ┌───────────────────────────────────────────────────────────────────────┐
 * │ REPLACE THIS MOCK WITH A REAL LOCAL MODEL                             │
 * │                                                                       │
 * │ 1. Run a local inference server that implements this exact endpoint    │
 * │    (Laya weights + an HTTP wrapper, vLLM, llama.cpp, Ollama shim...).  │
 * │ 2. Point DECISION_ENGINE_URL in the orchestrator at that server.       │
 * │ 3. Keep the request/response contract in contracts.ts unchanged.       │
 * │                                                                       │
 * │ The official Laya server (`pip install "laya[serve]"`; `laya-serve`)   │
 * │ speaks this contract. See README "Replacing the mock with local Laya". │
 * └───────────────────────────────────────────────────────────────────────┘
 */

export interface DecisionEngineAppOptions {
  /** Advertised in health responses; requests may still choose another ID. */
  model?: string;
  /** When set, every /v1 request must send `Authorization: Bearer <key>`. */
  apiKey?: string;
  mock?: MockDecisionModel;
  logger?: Logger;
  now?: () => Date;
}

function errorEnvelope(code: number, message: string, details?: unknown): unknown {
  return {
    code,
    message,
    ...(details !== undefined ? { details } : {}),
  };
}

export function createDecisionEngineApp(options: DecisionEngineAppOptions = {}): Express {
  const app = express();
  const mock = options.mock ?? new MockDecisionModel({ now: options.now });
  const advertisedModel = options.model ?? "convaiinnovations/laya";
  const startedAt = Date.now();

  app.disable("x-powered-by");
  app.use(express.json({ limit: "32kb", strict: true }));

  app.get("/healthz", (_request, response) => {
    response.json({
      status: "ok",
      provider: "mock-laya",
      model: advertisedModel,
      uptimeMs: Date.now() - startedAt,
    });
  });

  app.get("/v1/models", (_request, response) => {
    response.json({
      data: [{ id: advertisedModel, object: "model", owned_by: "local" }],
    });
  });

  app.use("/v1", (request: Request, response: Response, next: NextFunction) => {
    if (!options.apiKey) {
      next();
      return;
    }
    if (request.headers.authorization !== `Bearer ${options.apiKey}`) {
      response.status(401).json(errorEnvelope(401, "Unauthorized"));
      return;
    }
    next();
  });

  app.post("/v1/systemone", (request: Request, response: Response) => {
    const started = performance.now();

    const parsed = DecisionRequestSchema.safeParse(request.body);
    if (!parsed.success) {
      response.status(422).json(
        errorEnvelope(422, "Invalid decision request", z.flattenError(parsed.error)),
      );
      return;
    }

    // The world state is the domain contract. The mock refuses to decide on a
    // state it cannot validate, just as a production adapter should.
    const state = WorldStateSchema.safeParse(parsed.data.state);
    if (!state.success) {
      response.status(422).json(
        errorEnvelope(422, "State does not match WorldStateSchema", z.flattenError(state.error)),
      );
      return;
    }

    const answers = mock.answer(state.data, parsed.data.questions);
    const elapsedMs = Math.max(1, Math.round(performance.now() - started));
    const questionCount = Object.keys(parsed.data.questions).length;

    response
      .setHeader("x-cascade-engine", "mock-laya")
      .json({
        code: 0,
        message: "ok",
        data: {
          result: {
            model: parsed.data.model,
            answers,
            usage: {
              input_tokens: estimateTokens({
                state: state.data,
                questions: parsed.data.questions,
              }),
              output_tokens: questionCount * 8,
            },
            elapsedMs,
          },
          creditsUsed: 1,
        },
      });
  });

  app.use((_request, response) => {
    response.status(404).json(errorEnvelope(404, "Not found"));
  });

  app.use((error: unknown, _request: Request, response: Response, _next: NextFunction) => {
    const status =
      typeof error === "object" && error !== null && "status" in error
        ? Number((error as { status?: unknown }).status)
        : 500;

    if (status === 413) {
      response.status(413).json(errorEnvelope(413, "Request body exceeds 32 KiB"));
      return;
    }
    if (error instanceof SyntaxError && status === 400) {
      response.status(400).json(errorEnvelope(400, "Invalid JSON body"));
      return;
    }

    options.logger?.error({ err: error }, "Unhandled decision engine error");
    response.status(500).json(errorEnvelope(500, "Internal decision engine error"));
  });

  return app;
}

async function main(): Promise<void> {
  const config = loadConfig();
  const logger = createLogger(config.LOG_LEVEL, config.LOG_PRETTY);
  const app = createDecisionEngineApp({
    model: config.DECISION_MODEL,
    ...(config.DECISION_ENGINE_API_KEY
      ? { apiKey: config.DECISION_ENGINE_API_KEY }
      : {}),
    logger,
  });

  const server = app.listen(config.ENGINE_PORT, config.ENGINE_HOST, () => {
    logger.info(
      { url: `http://${config.ENGINE_HOST}:${config.ENGINE_PORT}`, model: config.DECISION_MODEL },
      "Decision engine listening (mock Laya)",
    );
  });

  const shutdown = (signal: string): void => {
    logger.info({ signal }, "Shutting down decision engine");
    server.close((error) => {
      if (error) {
        logger.error({ err: error }, "Error while closing server");
        process.exitCode = 1;
      }
      process.exit();
    });
    setTimeout(() => process.exit(1), 5_000).unref();
  };

  process.once("SIGINT", () => shutdown("SIGINT"));
  process.once("SIGTERM", () => shutdown("SIGTERM"));
}

const entry = process.argv[1];
if (entry && import.meta.url === pathToFileURL(path.resolve(entry)).href) {
  main().catch((error: unknown) => {
    // Startup failures are fatal and must be visible before any logger exists.
    console.error(error);
    process.exit(1);
  });
}
