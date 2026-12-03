import { z } from "zod";

/**
 * The TypeSafe / Jev decision contract.
 *
 * Request:  { model, state, questions }
 * Response: { code, message, data: { result: { answers, usage, elapsedMs } } }
 *
 * A second, unwrapped response shape (`{ model, answers, usage, elapsedMs }`)
 * is also accepted because the TypeSafe SDK docs and the Jev gateway show
 * slightly different envelopes. The client normalizes both into one typed
 * result, so the rest of the application never branches on wire format.
 *
 * Reference: https://docs.typesafe.ai/ and https://thejevai.com/docs
 */

export const MAX_QUESTIONS_PER_REQUEST = 8;
export const MAX_REQUEST_BYTES = 32 * 1024;

export const QuestionIdSchema = z
  .string()
  .min(1)
  .max(64)
  .regex(/^[A-Za-z0-9_.:-]+$/, "Question IDs may only contain letters, digits, _, ., : and -");

const InstructionsSchema = z.union([
  z.string().min(1).max(4_000),
  z.record(z.string(), z.unknown()),
  z.array(z.unknown()),
]);

const CriterionDescriptionSchema = z.union([
  z.string(),
  z.record(z.string(), z.unknown()),
  z.array(z.unknown()),
  z.null(),
]);

export type CriterionDescription = z.infer<typeof CriterionDescriptionSchema>;
export type Instructions = z.infer<typeof InstructionsSchema>;

/* -------------------------------------------------------------------------- */
/* Questions                                                                   */
/* -------------------------------------------------------------------------- */

export const ChoiceQuestionSchema = z
  .object({
    type: z.literal("choice"),
    instructions: InstructionsSchema,
    criteria: z
      .record(z.string().min(1).max(100), CriterionDescriptionSchema)
      .refine(
        (criteria) => Object.keys(criteria).length >= 2,
        "A Choice needs at least two options",
      )
      .refine(
        (criteria) => Object.keys(criteria).length <= 255,
        "A Choice supports at most 255 options",
      ),
  })
  .strict();

export const ScoreQuestionSchema = z
  .object({
    type: z.literal("score"),
    instructions: InstructionsSchema,
    criteria: z
      .array(CriterionDescriptionSchema)
      .min(2, "A Score needs at least two ordered levels")
      .max(10, "A Score supports at most ten ordered levels"),
  })
  .strict();

export const NoulQuestionSchema = z
  .object({
    type: z.literal("noul"),
    instructions: InstructionsSchema,
    criteria: z
      .object({
        true: CriterionDescriptionSchema.optional(),
        false: CriterionDescriptionSchema.optional(),
      })
      .strict()
      .optional(),
  })
  .strict();

export const QuestionSchema = z.discriminatedUnion("type", [
  ChoiceQuestionSchema,
  ScoreQuestionSchema,
  NoulQuestionSchema,
]);

export const QuestionMapSchema = z
  .record(QuestionIdSchema, QuestionSchema)
  .refine(
    (questions) => Object.keys(questions).length >= 1,
    "At least one question is required",
  )
  .refine(
    (questions) => Object.keys(questions).length <= MAX_QUESTIONS_PER_REQUEST,
    `At most ${MAX_QUESTIONS_PER_REQUEST} questions are allowed per request`,
  );

export type ChoiceQuestion = z.infer<typeof ChoiceQuestionSchema>;
export type ScoreQuestion = z.infer<typeof ScoreQuestionSchema>;
export type NoulQuestion = z.infer<typeof NoulQuestionSchema>;
export type Question = z.infer<typeof QuestionSchema>;
export type QuestionMap = Record<string, Question>;

/* -------------------------------------------------------------------------- */
/* Answers (normalized, always fully populated)                                */
/* -------------------------------------------------------------------------- */

export interface ChoiceAnswer {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface ScoreAnswer {
  type: "score";
  /** Probability-weighted position on the ordered criteria scale. */
  score: number;
  /** Maps "0".."n-1" to the criteria descriptions. */
  legend: Record<string, string>;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface NoulAnswer {
  type: "noul";
  /** Probability that the answer is yes, 0..1. */
  noul: number;
}

export type Answer = ChoiceAnswer | ScoreAnswer | NoulAnswer;

export type AnswerFor<Q extends Question> = Q extends { type: "choice" }
  ? ChoiceAnswer
  : Q extends { type: "score" }
    ? ScoreAnswer
    : Q extends { type: "noul" }
      ? NoulAnswer
      : never;

/** Maps a question map to the exact answer map the client returns. */
export type AnswersFor<Q extends QuestionMap> = {
  [K in keyof Q]: AnswerFor<Q[K]>;
};

/* -------------------------------------------------------------------------- */
/* Request                                                                     */
/* -------------------------------------------------------------------------- */

export const DecisionRequestSchema = z
  .object({
    model: z.string().min(1).max(200),
    state: z.union([
      z.string().max(MAX_REQUEST_BYTES),
      z.record(z.string(), z.unknown()),
      z.array(z.string()),
    ]),
    questions: QuestionMapSchema,
  })
  .strict();

export interface DecisionRequest<Q extends QuestionMap = QuestionMap> {
  model: string;
  state: unknown;
  questions: Q;
}

export interface TokenUsage {
  inputTokens: number;
  outputTokens: number;
  costUsd?: number;
}

export interface DecisionResult<Q extends QuestionMap = QuestionMap> {
  model: string;
  answers: AnswersFor<Q>;
  usage: TokenUsage;
  elapsedMs: number;
  creditsUsed?: number;
}

/* -------------------------------------------------------------------------- */
/* Raw response envelopes                                                      */
/* -------------------------------------------------------------------------- */

const RawUsageSchema = z.object({
  input_tokens: z.number().int().nonnegative().optional(),
  output_tokens: z.number().int().nonnegative().optional(),
  inputTokens: z.number().int().nonnegative().optional(),
  outputTokens: z.number().int().nonnegative().optional(),
  costUsd: z.number().nonnegative().optional(),
});

const RawChoiceAnswerSchema = z.object({
  type: z.literal("choice"),
  choice: z.string().min(1),
  probabilities: z.record(z.string(), z.number()).optional(),
  confidence: z.number().min(0).max(1).optional(),
});

const RawScoreAnswerSchema = z.object({
  type: z.literal("score"),
  score: z.number(),
  legend: z.record(z.string(), z.string()).optional(),
  probabilities: z.record(z.string(), z.number()).optional(),
  confidence: z.number().min(0).max(1).optional(),
});

const RawNoulAnswerSchema = z.object({
  type: z.literal("noul"),
  noul: z.number().min(0).max(1),
});

const RawAnswerSchema = z.discriminatedUnion("type", [
  RawChoiceAnswerSchema,
  RawScoreAnswerSchema,
  RawNoulAnswerSchema,
]);

const RawAnswerMapSchema = z.record(QuestionIdSchema, RawAnswerSchema);

const ResultCoreSchema = z.object({
  model: z.string().optional(),
  answers: RawAnswerMapSchema,
  usage: RawUsageSchema.optional(),
  elapsedMs: z.number().nonnegative().optional(),
});

const JevErrorEnvelopeSchema = z.object({
  code: z.number().int(),
  message: z.string().optional(),
});

const JevEnvelopeSchema = z.object({
  code: z.number().int(),
  message: z.string().optional(),
  data: z.object({
    result: ResultCoreSchema,
    creditsUsed: z.number().nonnegative().optional(),
  }),
});

const DirectEnvelopeSchema = z.object({
  model: z.string().optional(),
  answers: RawAnswerMapSchema,
  usage: RawUsageSchema.optional(),
  elapsedMs: z.number().nonnegative().optional(),
});

export type RawAnswer = z.infer<typeof RawAnswerSchema>;

/* -------------------------------------------------------------------------- */
/* Errors                                                                      */
/* -------------------------------------------------------------------------- */

export class DecisionContractError extends Error {
  override readonly name = "DecisionContractError";

  constructor(
    message: string,
    readonly details?: unknown,
  ) {
    super(message);
  }
}

/* -------------------------------------------------------------------------- */
/* Typed question builders (validate at construction time)                     */
/* -------------------------------------------------------------------------- */

export function choiceQuestion(
  instructions: Instructions,
  criteria: Record<string, CriterionDescription>,
): ChoiceQuestion {
  return ChoiceQuestionSchema.parse({ type: "choice", instructions, criteria });
}

export function scoreQuestion(
  instructions: Instructions,
  criteria: CriterionDescription[],
): ScoreQuestion {
  return ScoreQuestionSchema.parse({ type: "score", instructions, criteria });
}

export function noulQuestion(
  instructions: Instructions,
  criteria?: { true?: CriterionDescription; false?: CriterionDescription },
): NoulQuestion {
  return NoulQuestionSchema.parse({ type: "noul", instructions, criteria });
}

/* -------------------------------------------------------------------------- */
/* Normalization                                                               */
/* -------------------------------------------------------------------------- */

export function normalizeUsage(raw: z.infer<typeof RawUsageSchema> | undefined): TokenUsage {
  return {
    inputTokens: raw?.input_tokens ?? raw?.inputTokens ?? 0,
    outputTokens: raw?.output_tokens ?? raw?.outputTokens ?? 0,
    ...(raw?.costUsd !== undefined ? { costUsd: raw.costUsd } : {}),
  };
}

export function parseDecisionEnvelope(body: unknown): {
  core: z.infer<typeof ResultCoreSchema>;
  creditsUsed?: number;
} {
  // Error responses may omit `data` entirely, so detect a non-zero code before
  // requiring the success envelope.
  const errorEnvelope = JevErrorEnvelopeSchema.safeParse(body);
  if (errorEnvelope.success && errorEnvelope.data.code !== 0) {
    throw new DecisionContractError(
      `Decision engine returned code ${errorEnvelope.data.code}: ${errorEnvelope.data.message ?? "unknown error"}`,
      body,
    );
  }

  const jev = JevEnvelopeSchema.safeParse(body);
  if (jev.success) {
    if (jev.data.code !== 0) {
      throw new DecisionContractError(
        `Decision engine returned code ${jev.data.code}: ${jev.data.message ?? "unknown error"}`,
        jev.data,
      );
    }
    return {
      core: jev.data.data.result,
      ...(jev.data.data.creditsUsed !== undefined
        ? { creditsUsed: jev.data.data.creditsUsed }
        : {}),
    };
  }

  const direct = DirectEnvelopeSchema.safeParse(body);
  if (direct.success) {
    return { core: direct.data };
  }

  throw new DecisionContractError(
    `Response does not match a known decision envelope: ${z.prettifyError(jev.error)}`,
    body,
  );
}

function normalizeProbabilities(
  probabilities: Record<string, number> | undefined,
  expectedKeys: string[],
): Record<string, number> {
  if (!probabilities) {
    throw new DecisionContractError("Answer is missing probabilities");
  }

  const cleaned: Record<string, number> = {};
  let total = 0;
  for (const [key, value] of Object.entries(probabilities)) {
    if (!Number.isFinite(value) || value < 0) {
      throw new DecisionContractError(`Invalid probability for "${key}": ${String(value)}`);
    }
    cleaned[key] = value;
    total += value;
  }

  if (total <= 0) {
    throw new DecisionContractError("Probabilities sum to zero");
  }

  for (const key of expectedKeys) {
    cleaned[key] ??= 0;
  }

  const normalized: Record<string, number> = {};
  for (const [key, value] of Object.entries(cleaned)) {
    normalized[key] = value / total;
  }
  return normalized;
}

function topProbability(probabilities: Record<string, number>): number {
  return Math.max(0, ...Object.values(probabilities));
}

/**
 * Validates that the response answers every question with the right answer
 * type, and fills in confidence/legend where an upstream model omitted them.
 * This is the runtime boundary that makes the rest of the app end-to-end typed.
 */
export function normalizeAnswers<Q extends QuestionMap>(
  questions: Q,
  rawAnswers: Record<string, RawAnswer>,
): AnswersFor<Q> {
  const normalized: Record<string, Answer> = {};

  for (const [id, question] of Object.entries(questions)) {
    const raw = rawAnswers[id];
    if (!raw) {
      throw new DecisionContractError(`Missing answer for question "${id}"`);
    }

    if (raw.type !== question.type) {
      throw new DecisionContractError(
        `Question "${id}" is ${question.type} but the answer is ${raw.type}`,
      );
    }

    switch (question.type) {
      case "choice": {
        const answer = raw as z.infer<typeof RawChoiceAnswerSchema>;
        if (!(answer.choice in question.criteria)) {
          throw new DecisionContractError(
            `Answer for "${id}" selected "${answer.choice}", which is not in the criteria`,
          );
        }
        const probabilities = normalizeProbabilities(
          answer.probabilities,
          Object.keys(question.criteria),
        );
        normalized[id] = {
          type: "choice",
          choice: answer.choice,
          probabilities,
          confidence: answer.confidence ?? topProbability(probabilities),
        };
        break;
      }

      case "score": {
        const answer = raw as z.infer<typeof RawScoreAnswerSchema>;
        const levelKeys = question.criteria.map((_, index) => String(index));
        const probabilities = normalizeProbabilities(answer.probabilities, levelKeys);
        const legend =
          answer.legend ??
          Object.fromEntries(
            question.criteria.map((description, index) => [
              String(index),
              typeof description === "string"
                ? description
                : JSON.stringify(description),
            ]),
          );
        const maxScore = question.criteria.length - 1;
        normalized[id] = {
          type: "score",
          score: Math.min(maxScore, Math.max(0, answer.score)),
          legend,
          probabilities,
          confidence: answer.confidence ?? topProbability(probabilities),
        };
        break;
      }

      case "noul": {
        const answer = raw as z.infer<typeof RawNoulAnswerSchema>;
        normalized[id] = { type: "noul", noul: answer.noul };
        break;
      }
    }
  }

  return normalized as AnswersFor<Q>;
}

/** Enforces the same 32 KiB request ceiling the hosted API applies. */
export function assertRequestSize(request: unknown): void {
  const bytes = Buffer.byteLength(JSON.stringify(request), "utf8");
  if (bytes > MAX_REQUEST_BYTES) {
    throw new DecisionContractError(
      `Request is ${bytes} bytes, exceeding the ${MAX_REQUEST_BYTES}-byte limit`,
    );
  }
}

/** Rough token estimate for the mock engine's usage reporting. */
export function estimateTokens(value: unknown): number {
  return Math.max(1, Math.ceil(Buffer.byteLength(JSON.stringify(value), "utf8") / 4));
}
