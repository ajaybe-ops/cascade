import {
  DecisionContractError,
  estimateTokens,
  type AnswersFor,
  type DecisionResult,
  type QuestionMap,
} from "./contracts.js";
import type { DecisionClient } from "./cascade.js";
import { MockDecisionModel } from "./mock-model.js";
import { WorldStateSchema } from "../world-model/schema.js";

/**
 * In-process adapter that exposes `MockDecisionModel` through the same
 * `DecisionClient` interface the HTTP engines implement.
 *
 * It is the default engine, the teacher used to label synthetic fine-tuning
 * data, and the fallback when a local Laya adapter is configured but
 * unreachable. Keeping it in one class means the mock heuristics are still
 * defined in exactly one place: `mock-model.ts`.
 */
export class MockDecisionClient implements DecisionClient {
  constructor(
    private readonly mock: MockDecisionModel = new MockDecisionModel(),
    private readonly model = "convaiinnovations/laya",
  ) {}

  async decide<Q extends QuestionMap>(
    state: unknown,
    questions: Q,
  ): Promise<DecisionResult<Q>> {
    const parsed = WorldStateSchema.safeParse(state);
    if (!parsed.success) {
      throw new DecisionContractError(
        `State does not match WorldStateSchema: ${parsed.error.message}`,
      );
    }

    const answers: AnswersFor<Q> = this.mock.answer(parsed.data, questions);
    const questionCount = Object.keys(questions).length;

    return {
      model: this.model,
      answers,
      usage: {
        inputTokens: estimateTokens({ state: parsed.data, questions }),
        outputTokens: questionCount * 8,
      },
      elapsedMs: 1,
      creditsUsed: 1,
    };
  }
}
