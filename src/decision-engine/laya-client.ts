import {
  estimateTokens,
  normalizeAnswers,
  normalizeUsage,
  parseDecisionEnvelope,
  type DecisionResult,
  type QuestionMap,
  type RawAnswer,
} from "./contracts.js";
import type { DecisionClient } from "./cascade.js";

/**
 * Client for a local Laya deployment.
 *
 * Two wire formats are supported because two kinds of server exist in practice:
 *
 *   openai  POST /v1/chat/completions  (the OpenAI-compatible wrapper the
 *           Cascade fine-tuning guide recommends; JSON-schema response_format)
 *   native  POST /v1/systemone         (the endpoint `laya-serve` ships with)
 *
 * `protocol: "auto"` tries the OpenAI-compatible path first and falls back to
 * the native path when the server clearly does not implement it. Both paths end
 * in `normalizeAnswers`, so the rest of Cascade only ever sees the typed
 * `DecisionResult` contract.
 */

export type LayaProtocol = "auto" | "openai" | "native";

export interface LayaClientOptions {
  baseUrl: string;
  model?: string;
  protocol?: LayaProtocol;
  apiKey?: string;
  timeoutMs?: number;
  maxRetries?: number;
  fetchImpl?: typeof fetch;
}

export class LayaClientError extends Error {
  override readonly name = "LayaClientError";

  constructor(
    message: string,
    readonly details: {
      protocol?: Exclude<LayaProtocol, "auto">;
      status?: number;
      retryable?: boolean;
      /** True when `auto` should try the other wire protocol. */
      tryNextProtocol?: boolean;
      body?: string;
      cause?: unknown;
    } = {},
  ) {
    super(message, { cause: details.cause });
  }
}

interface HttpResult {
  status: number;
  body: unknown;
  text: string;
}

const DEFAULT_TIMEOUT_MS = 60_000;
const DEFAULT_MAX_RETRIES = 2;
const RETRY_BASE_MS = 250;

const SYSTEM_PROMPT = [
  "You are Laya, a calibrated typed-decision model inside Cascade.",
  "You receive a validated incident world state and a map of typed questions.",
  "Answer every question. Never invent a question ID.",
  "",
  "Question types:",
  "- choice: return one criterion key plus a probability distribution over ALL criteria keys.",
  "- score: return a probability-weighted position on the ordered scale plus a distribution",
  '  keyed "0".."n-1", where n is the number of criteria.',
  "- noul: return the probability that the answer is yes, in [0, 1].",
  "",
  'Reply with strict JSON only: {"answers": {"<question id>": {"type": "...", ...}}}.',
  "Probabilities must be non-negative and sum to 1.",
].join("\n");

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function probabilityMap(keys: readonly string[]): Record<string, unknown> {
  return {
    type: "object",
    additionalProperties: false,
    required: [...keys],
    properties: Object.fromEntries(
      keys.map((key) => [key, { type: "number", minimum: 0, maximum: 1 }]),
    ),
  };
}

function choiceAnswerSchema(criteria: readonly string[]): Record<string, unknown> {
  return {
    type: "object",
    additionalProperties: false,
    required: ["type", "choice", "probabilities"],
    properties: {
      type: { const: "choice" },
      choice: { type: "string", enum: [...criteria] },
      probabilities: probabilityMap(criteria),
    },
  };
}

function scoreAnswerSchema(levels: number): Record<string, unknown> {
  const keys = Array.from({ length: levels }, (_, index) => String(index));
  return {
    type: "object",
    additionalProperties: false,
    required: ["type", "score", "probabilities"],
    properties: {
      type: { const: "score" },
      score: { type: "number", minimum: 0, maximum: Math.max(0, levels - 1) },
      probabilities: probabilityMap(keys),
    },
  };
}

function noulAnswerSchema(): Record<string, unknown> {
  return {
    type: "object",
    additionalProperties: false,
    required: ["type", "noul"],
    properties: {
      type: { const: "noul" },
      noul: { type: "number", minimum: 0, maximum: 1 },
    },
  };
}

/** JSON schema handed to an OpenAI-compatible server's `response_format`. */
export function buildResponseSchema(questions: QuestionMap): Record<string, unknown> {
  const properties: Record<string, unknown> = {};
  for (const [id, question] of Object.entries(questions)) {
    if (question.type === "choice") {
      properties[id] = choiceAnswerSchema(Object.keys(question.criteria));
    } else if (question.type === "score") {
      properties[id] = scoreAnswerSchema(question.criteria.length);
    } else {
      properties[id] = noulAnswerSchema();
    }
  }

  return {
    type: "object",
    additionalProperties: false,
    required: ["answers"],
    properties: {
      answers: {
        type: "object",
        additionalProperties: false,
        required: Object.keys(questions),
        properties,
      },
    },
  };
}

function stripCodeFence(value: string): string {
  const trimmed = value.trim();
  const match = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed);
  return match?.[1] ?? trimmed;
}

function extractContent(body: unknown): string {
  const root = body as
    | {
        choices?: Array<{
          message?: { content?: unknown };
          text?: unknown;
        }>;
      }
    | null;

  const choice = root?.choices?.[0];
  const content = choice?.message?.content;
  if (typeof content === "string" && content.trim() !== "") {
    return stripCodeFence(content);
  }

  if (Array.isArray(content)) {
    const joined = content
      .map((part) => {
        if (typeof part === "string") return part;
        if (
          typeof part === "object" &&
          part !== null &&
          "text" in part &&
          typeof (part as { text?: unknown }).text === "string"
        ) {
          return (part as { text: string }).text;
        }
        return "";
      })
      .join("")
      .trim();
    if (joined !== "") return stripCodeFence(joined);
  }

  if (typeof choice?.text === "string" && choice.text.trim() !== "") {
    return stripCodeFence(choice.text);
  }

  throw new LayaClientError(
    "Laya returned no message content",
    { protocol: "openai", retryable: false, tryNextProtocol: true },
  );
}

function parseAnswerObject(content: string): Record<string, RawAnswer> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(content);
  } catch (error) {
    throw new LayaClientError(
      "Laya returned content that is not valid JSON",
      {
        protocol: "openai",
        retryable: false,
        tryNextProtocol: true,
        body: content.slice(0, 2_000),
        cause: error,
      },
    );
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new LayaClientError("Laya returned JSON that is not an answer object", {
      protocol: "openai",
      retryable: false,
      tryNextProtocol: true,
    });
  }

  const record = parsed as Record<string, unknown>;
  const answers =
    typeof record.answers === "object" && record.answers !== null
      ? (record.answers as Record<string, RawAnswer>)
      : (record as Record<string, RawAnswer>);

  return answers;
}

function usageFromOpenAI(body: unknown): {
  inputTokens: number;
  outputTokens: number;
} {
  const usage = (body as { usage?: Record<string, unknown> } | null)?.usage;
  const input = usage?.prompt_tokens ?? usage?.input_tokens;
  const output = usage?.completion_tokens ?? usage?.output_tokens;
  return {
    inputTokens: typeof input === "number" ? input : 0,
    outputTokens: typeof output === "number" ? output : 0,
  };
}

export class LayaClient implements DecisionClient {
  private readonly baseUrl: string;
  private readonly model: string;
  private readonly protocol: LayaProtocol;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;
  private readonly maxRetries: number;
  private readonly fetchImpl: typeof fetch;

  constructor(options: LayaClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, "");
    this.model = options.model ?? "convaiinnovations/laya";
    this.protocol = options.protocol ?? "auto";
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.maxRetries = options.maxRetries ?? DEFAULT_MAX_RETRIES;
    this.fetchImpl = options.fetchImpl ?? fetch;
  }

  async decide<Q extends QuestionMap>(
    state: unknown,
    questions: Q,
    options: { signal?: AbortSignal } = {},
  ): Promise<DecisionResult<Q>> {
    const protocols: Array<Exclude<LayaProtocol, "auto">> =
      this.protocol === "auto" ? ["openai", "native"] : [this.protocol];

    let lastError: unknown;
    for (const protocol of protocols) {
      try {
        return protocol === "openai"
          ? await this.decideOpenAI(state, questions, options)
          : await this.decideNative(state, questions, options);
      } catch (error) {
        lastError = error;
        if (!(error instanceof LayaClientError)) throw error;
        if (this.protocol !== "auto" || !error.details.tryNextProtocol) {
          throw error;
        }
      }
    }

    throw lastError instanceof Error
      ? lastError
      : new LayaClientError("Laya decision failed", { retryable: false });
  }

  /** Best-effort liveness probe used by the evaluator before a long run. */
  async health(timeoutMs = 1_500): Promise<boolean> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await this.fetchImpl(`${this.baseUrl}/health`, {
        method: "GET",
        signal: controller.signal,
      });
      return response.ok;
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  private async decideOpenAI<Q extends QuestionMap>(
    state: unknown,
    questions: Q,
    options: { signal?: AbortSignal },
  ): Promise<DecisionResult<Q>> {
    const started = performance.now();

    const body = {
      model: this.model,
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        {
          role: "user",
          content: JSON.stringify({ state, questions }),
        },
      ],
      temperature: 0,
      max_tokens: 2_048,
      response_format: {
        type: "json_schema",
        json_schema: {
          name: "cascade_decision",
          strict: true,
          schema: buildResponseSchema(questions),
        },
      },
    };

    const response = await this.post("/v1/chat/completions", body, "openai", options);
    const content = extractContent(response.body);

    let answers;
    try {
      answers = normalizeAnswers(questions, parseAnswerObject(content));
    } catch (error) {
      if (error instanceof LayaClientError) throw error;
      throw new LayaClientError(
        "Laya returned answers that do not match the typed decision contract",
        {
          protocol: "openai",
          retryable: false,
          tryNextProtocol: true,
          body: content.slice(0, 2_000),
          cause: error,
        },
      );
    }

    const usage = usageFromOpenAI(response.body);
    return {
      model: this.model,
      answers,
      usage: {
        inputTokens:
          usage.inputTokens || estimateTokens({ state, questions }),
        outputTokens:
          usage.outputTokens || Object.keys(questions).length * 8,
      },
      elapsedMs: Math.max(1, Math.round(performance.now() - started)),
    };
  }

  private async decideNative<Q extends QuestionMap>(
    state: unknown,
    questions: Q,
    options: { signal?: AbortSignal },
  ): Promise<DecisionResult<Q>> {
    const started = performance.now();
    const response = await this.post(
      "/v1/systemone",
      { model: this.model, state, questions },
      "native",
      options,
    );

    let parsed;
    try {
      parsed = parseDecisionEnvelope(response.body);
    } catch (error) {
      throw new LayaClientError(
        "Laya native response does not match the decision envelope",
        {
          protocol: "native",
          retryable: false,
          tryNextProtocol: false,
          body: JSON.stringify(response.body).slice(0, 2_000),
          cause: error,
        },
      );
    }

    let answers;
    try {
      answers = normalizeAnswers(questions, parsed.core.answers);
    } catch (error) {
      throw new LayaClientError(
        "Laya native answers do not match the typed decision contract",
        {
          protocol: "native",
          retryable: false,
          body: JSON.stringify(parsed.core.answers).slice(0, 2_000),
          cause: error,
        },
      );
    }

    return {
      model: parsed.core.model ?? this.model,
      answers,
      usage: normalizeUsage(parsed.core.usage),
      elapsedMs:
        parsed.core.elapsedMs ??
        Math.max(1, Math.round(performance.now() - started)),
      ...(parsed.creditsUsed !== undefined
        ? { creditsUsed: parsed.creditsUsed }
        : {}),
    };
  }

  private async post(
    path: string,
    body: unknown,
    protocol: Exclude<LayaProtocol, "auto">,
    options: { signal?: AbortSignal },
  ): Promise<HttpResult> {
    let attempt = 0;

    for (;;) {
      let response: HttpResult;
      try {
        response = await this.request(path, body, options);
      } catch (error) {
        if (error instanceof LayaClientError && error.details.retryable && attempt < this.maxRetries) {
          await delay(RETRY_BASE_MS * 2 ** attempt);
          attempt += 1;
          continue;
        }
        throw error;
      }

      if (response.status >= 200 && response.status < 300) {
        return response;
      }

      const retryable = response.status === 429 || response.status >= 500;
      if (retryable && attempt < this.maxRetries) {
        await delay(RETRY_BASE_MS * 2 ** attempt);
        attempt += 1;
        continue;
      }

      const bodyText = response.text.slice(0, 2_000);
      const lower = bodyText.toLowerCase();
      const tryNextProtocol =
        protocol === "openai" &&
        (response.status === 404 ||
          response.status === 405 ||
          response.status === 400 ||
          lower.includes("response_format") ||
          lower.includes("json_schema") ||
          lower.includes("unknown field") ||
          lower.includes("unsupported"));

      throw new LayaClientError(
        `Laya ${path} returned HTTP ${response.status}`,
        {
          protocol,
          status: response.status,
          retryable,
          tryNextProtocol,
          body: bodyText,
        },
      );
    }
  }

  private async request(
    path: string,
    body: unknown,
    options: { signal?: AbortSignal },
  ): Promise<HttpResult> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    const onAbort = (): void => controller.abort();

    if (options.signal) {
      if (options.signal.aborted) controller.abort();
      else options.signal.addEventListener("abort", onAbort, { once: true });
    }

    try {
      const response = await this.fetchImpl(`${this.baseUrl}${path}`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...(this.apiKey
            ? { authorization: `Bearer ${this.apiKey}` }
            : {}),
        },
        body: JSON.stringify(body),
        signal: controller.signal,
      });

      const text = await response.text();
      let parsed: unknown = null;
      if (text.trim() !== "") {
        try {
          parsed = JSON.parse(text);
        } catch {
          parsed = null;
        }
      }

      return { status: response.status, body: parsed, text };
    } catch (error) {
      if ((error as Error).name === "AbortError") {
        throw new LayaClientError(
          `Laya request to ${this.baseUrl}${path} timed out after ${this.timeoutMs} ms`,
          { retryable: true, cause: error },
        );
      }
      throw new LayaClientError(
        `Could not reach Laya at ${this.baseUrl}${path}`,
        { retryable: true, cause: error },
      );
    } finally {
      clearTimeout(timer);
      options.signal?.removeEventListener("abort", onAbort);
    }
  }
}

/**
 * Try the adapter first and fall back to the in-process mock on any failure.
 *
 * The fallback is explicit and logged by the caller: availability wins, but an
 * operator can still see that the fine-tuned adapter was not used.
 */
export class FallbackDecisionClient implements DecisionClient {
  constructor(
    private readonly primary: DecisionClient,
    private readonly fallback: DecisionClient,
    private readonly onError?: (error: unknown) => void,
  ) {}

  async decide<Q extends QuestionMap>(
    state: unknown,
    questions: Q,
    options: { signal?: AbortSignal } = {},
  ): Promise<DecisionResult<Q>> {
    try {
      return await this.primary.decide(state, questions, options);
    } catch (error) {
      this.onError?.(error);
      return this.fallback.decide(state, questions, options);
    }
  }
}
