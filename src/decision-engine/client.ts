import { z } from "zod";
import {
  DecisionContractError,
  DecisionRequestSchema,
  assertRequestSize,
  normalizeAnswers,
  normalizeUsage,
  parseDecisionEnvelope,
  type DecisionResult,
  type QuestionMap,
} from "./contracts.js";

/**
 * Typed HTTP client for any server that implements the /v1/systemone contract.
 *
 * It validates the outgoing request, retries transient failures with backoff,
 * validates the incoming envelope, and returns `AnswersFor<Q>` — so a typo in
 * a question ID or an answer type mismatch becomes a compile-time error.
 */

export interface DecisionEngineClientOptions {
  baseUrl: string;
  model: string;
  apiKey?: string;
  timeoutMs?: number;
  maxRetries?: number;
  fetchImpl?: typeof fetch;
}

export class DecisionEngineError extends Error {
  override readonly name = "DecisionEngineError";

  constructor(
    message: string,
    readonly options: {
      status?: number;
      retryable: boolean;
      body?: string;
      cause?: unknown;
    },
  ) {
    super(message, options.cause !== undefined ? { cause: options.cause } : undefined);
  }
}

const RETRYABLE_STATUS = new Set([408, 425, 429, 500, 502, 503, 504, 529]);

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseRetryAfter(header: string | null): number | undefined {
  if (!header) return undefined;
  const seconds = Number(header);
  if (Number.isFinite(seconds)) return Math.max(0, seconds * 1_000);
  const date = Date.parse(header);
  if (!Number.isNaN(date)) return Math.max(0, date - Date.now());
  return undefined;
}

export class DecisionEngineClient {
  private readonly baseUrl: string;
  private readonly model: string;
  private readonly apiKey: string | undefined;
  private readonly timeoutMs: number;
  private readonly maxRetries: number;
  private readonly fetchImpl: typeof fetch;

  constructor(options: DecisionEngineClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, "");
    this.model = options.model;
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs ?? 15_000;
    this.maxRetries = options.maxRetries ?? 2;
    this.fetchImpl = options.fetchImpl ?? fetch;
  }

  async decide<Q extends QuestionMap>(
    state: unknown,
    questions: Q,
    options: { signal?: AbortSignal } = {},
  ): Promise<DecisionResult<Q>> {
    const request = {
      model: this.model,
      state,
      questions,
    };

    const parsed = DecisionRequestSchema.safeParse(request);
    if (!parsed.success) {
      throw new DecisionContractError(
        `Outgoing decision request is invalid:\n${z.prettifyError(parsed.error)}`,
        parsed.error,
      );
    }
    assertRequestSize(request);

    let lastError: unknown;

    for (let attempt = 0; attempt <= this.maxRetries; attempt += 1) {
      try {
        return await this.attempt(questions, request, options.signal);
      } catch (error) {
        lastError = error;
        const retryable =
          error instanceof DecisionEngineError
            ? error.options.retryable
            : false;

        if (!retryable || attempt === this.maxRetries) {
          throw error;
        }

        const retryAfterMs =
          error instanceof DecisionEngineError && error.options.status === 429
            ? parseRetryAfter(
                (error.options as { retryAfter?: string }).retryAfter ?? null,
              )
            : undefined;

        const backoff = Math.min(5_000, 250 * 2 ** attempt);
        const delay = Math.min(5_000, retryAfterMs ?? backoff);
        await sleep(delay);
      }
    }

    throw lastError;
  }

  private async attempt<Q extends QuestionMap>(
    questions: Q,
    request: unknown,
    externalSignal?: AbortSignal,
  ): Promise<DecisionResult<Q>> {
    const timeoutSignal = AbortSignal.timeout(this.timeoutMs);
    const signal = externalSignal
      ? AbortSignal.any([externalSignal, timeoutSignal])
      : timeoutSignal;

    const headers: Record<string, string> = {
      "content-type": "application/json",
      accept: "application/json",
    };
    if (this.apiKey) {
      headers.authorization = `Bearer ${this.apiKey}`;
    }

    let response: Response;
    try {
      response = await this.fetchImpl(`${this.baseUrl}/v1/systemone`, {
        method: "POST",
        headers,
        body: JSON.stringify(request),
        signal,
      });
    } catch (error) {
      if (externalSignal?.aborted) {
        throw new DecisionEngineError("Decision request was aborted", {
          retryable: false,
          cause: error,
        });
      }
      throw new DecisionEngineError(
        `Could not reach decision engine at ${this.baseUrl}: ${
          error instanceof Error ? error.message : String(error)
        }`,
        { retryable: true, cause: error },
      );
    }

    const text = await response.text();
    if (text.length > 1_000_000) {
      throw new DecisionContractError("Decision engine response exceeded 1 MB");
    }

    if (!response.ok) {
      const retryAfter = response.headers.get("retry-after") ?? undefined;
      const retryable = RETRYABLE_STATUS.has(response.status);
      const error = new DecisionEngineError(
        `Decision engine returned HTTP ${response.status}: ${text.slice(0, 500)}`,
        {
          status: response.status,
          retryable,
          body: text,
        },
      );
      // Keep Retry-After for the retry loop without widening the public shape.
      (error.options as { retryAfter?: string }).retryAfter = retryAfter;
      throw error;
    }

    let body: unknown;
    try {
      body = JSON.parse(text) as unknown;
    } catch (error) {
      throw new DecisionContractError(
        `Decision engine returned invalid JSON: ${text.slice(0, 300)}`,
        error,
      );
    }

    const { core, creditsUsed } = parseDecisionEnvelope(body);
    const answers = normalizeAnswers(questions, core.answers);

    return {
      model: core.model ?? this.model,
      answers,
      usage: normalizeUsage(core.usage),
      elapsedMs: core.elapsedMs ?? 0,
      ...(creditsUsed !== undefined ? { creditsUsed } : {}),
    };
  }
}
