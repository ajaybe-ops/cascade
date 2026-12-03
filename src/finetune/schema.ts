import { z } from "zod";
import {
  QuestionMapSchema,
  type Answer,
  type AnswersFor,
  type QuestionMap,
} from "../decision-engine/contracts.js";
import { WorldStateSchema } from "../world-model/schema.js";

/**
 * The on-disk fine-tuning contract.
 *
 * One JSONL line is one decision level (sketch / refine / act), not a whole
 * incident. That is exactly the unit Laya trains on: a state, a typed question
 * map, and either a hard `expected` label or a `gold` distribution. Keeping one
 * line per level means the same file can be fed to `laya-train` unchanged.
 *
 * `expected` follows Laya's own schema:
 *   - choice: the criterion key
 *   - score: a fractional level index (1.5 splits weight between 1 and 2)
 *   - noul: a boolean
 *
 * `gold` follows Laya's `{probabilities: {...}}` schema:
 *   - choice: criterion key -> probability
 *   - score: level index as a string -> probability
 *   - noul: "false" / "true" -> probability
 */

export const TrainingLevelSchema = z.enum(["sketch", "refine", "act"]);
export type TrainingLevel = z.infer<typeof TrainingLevelSchema>;

export const ExpectedValueSchema = z.union([
  z.string(),
  z.number().finite(),
  z.boolean(),
]);
export type ExpectedValue = z.infer<typeof ExpectedValueSchema>;

export const GoldEntrySchema = z
  .object({
    probabilities: z.record(z.string(), z.number().finite().nonnegative()),
  })
  .strict();
export type GoldEntry = z.infer<typeof GoldEntrySchema>;

export const TrainingRecordMetadataSchema = z
  .object({
    teacher: z.enum(["mock", "policy", "recorded-model"]).optional(),
    tick: z.number().int().nonnegative().optional(),
    decisionRunId: z.number().int().nonnegative().optional(),
    actionMode: z.string().optional(),
    generatedAt: z.string().optional(),
    /** All levels of one state share this id, so splits never leak a state. */
    groupId: z.string().min(1),
  })
  .strict();
export type TrainingRecordMetadata = z.infer<typeof TrainingRecordMetadataSchema>;

export const TrainingRecordSchema = z
  .object({
    id: z.string().min(1),
    source: z.enum(["history", "synthetic"]),
    level: TrainingLevelSchema,
    state: WorldStateSchema,
    questions: QuestionMapSchema,
    expected: z.record(z.string(), ExpectedValueSchema),
    gold: z.record(z.string(), GoldEntrySchema),
    metadata: TrainingRecordMetadataSchema,
  })
  .strict();
export type TrainingRecord = z.infer<typeof TrainingRecordSchema>;

/** Convert normalized Cascade answers into Laya's expected/gold labels. */
export function labelsFromAnswers<Q extends QuestionMap>(
  questions: Q,
  answers: AnswersFor<Q>,
): {
  expected: Record<string, ExpectedValue>;
  gold: Record<string, GoldEntry>;
} {
  const expected: Record<string, ExpectedValue> = {};
  const gold: Record<string, GoldEntry> = {};
  const answerMap = answers as Record<string, Answer>;

  for (const [id, question] of Object.entries(questions)) {
    const answer = answerMap[id];
    if (!answer) {
      throw new Error(`Answer map is missing question "${id}"`);
    }

    switch (question.type) {
      case "choice": {
        if (answer.type !== "choice") {
          throw new Error(`Question "${id}" is choice but answer is ${answer.type}`);
        }
        if (!(answer.choice in question.criteria)) {
          throw new Error(
            `Answer for "${id}" selected "${answer.choice}", which is not a criterion`,
          );
        }
        expected[id] = answer.choice;
        gold[id] = { probabilities: { ...answer.probabilities } };
        break;
      }

      case "score": {
        if (answer.type !== "score") {
          throw new Error(`Question "${id}" is score but answer is ${answer.type}`);
        }
        expected[id] = Number(answer.score.toFixed(4));
        gold[id] = { probabilities: { ...answer.probabilities } };
        break;
      }

      case "noul": {
        if (answer.type !== "noul") {
          throw new Error(`Question "${id}" is noul but answer is ${answer.type}`);
        }
        expected[id] = answer.noul >= 0.5;
        gold[id] = {
          probabilities: {
            false: Number((1 - answer.noul).toFixed(6)),
            true: Number(answer.noul.toFixed(6)),
          },
        };
        break;
      }
    }
  }

  return { expected, gold };
}

/**
 * Move most of a distribution onto a policy-selected label while preserving a
 * valid probability simplex. Used when a recorded decision run carries the
 * action policy actually executed, which can differ from the model's argmax.
 */
export function alignDistribution(
  probabilities: Record<string, number>,
  label: string,
  strength = 0.85,
): Record<string, number> {
  const keys = Object.keys(probabilities);
  if (!keys.includes(label)) return probabilities;
  if (keys.length === 1) return { [label]: 1 };

  const bounded = Math.min(1, Math.max(0, strength));
  const others = keys.filter((key) => key !== label);
  const otherTotal = others.reduce(
    (sum, key) => sum + (probabilities[key] ?? 0),
    0,
  );

  const aligned: Record<string, number> = { [label]: bounded };
  if (otherTotal <= 0) {
    for (const key of others) {
      aligned[key] = (1 - bounded) / others.length;
    }
    return aligned;
  }

  for (const key of others) {
    aligned[key] = (1 - bounded) * ((probabilities[key] ?? 0) / otherTotal);
  }
  return aligned;
}

/** The stable identity of one world state inside an export. */
export function stateGroupId(state: { incidentId: string; updatedAt: string }): string {
  return `${state.incidentId}@${state.updatedAt}`;
}
