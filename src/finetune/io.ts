import fs from "node:fs";
import path from "node:path";
import {
  TrainingRecordSchema,
  type TrainingRecord,
} from "./schema.js";

/**
 * JSONL I/O for the fine-tuning pipeline.
 *
 * The split is grouped by `metadata.groupId` so every level of one world state
 * lands on the same side. Shuffling individual records would leak the state and
 * its coarse answers into validation, which inflates the measured accuracy.
 */

export class FinetuneIoError extends Error {
  override readonly name = "FinetuneIoError";
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

export function writeJsonl(filePath: string, records: readonly TrainingRecord[]): void {
  const absolute = path.resolve(filePath);
  fs.mkdirSync(path.dirname(absolute), { recursive: true });

  const lines = records.map((record) =>
    JSON.stringify(TrainingRecordSchema.parse(record)),
  );
  fs.writeFileSync(
    absolute,
    lines.length > 0 ? `${lines.join("\n")}\n` : "",
    "utf8",
  );
}

export function readJsonl(filePath: string): TrainingRecord[] {
  const absolute = path.resolve(filePath);
  if (!fs.existsSync(absolute)) {
    throw new FinetuneIoError(`Training file not found: ${absolute}`);
  }

  const records: TrainingRecord[] = [];
  const lines = fs.readFileSync(absolute, "utf8").split(/\r?\n/);
  lines.forEach((line, index) => {
    const trimmed = line.trim();
    if (trimmed === "" || trimmed.startsWith("#")) return;

    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (error) {
      throw new FinetuneIoError(
        `${absolute}:${index + 1} is not valid JSON: ${(error as Error).message}`,
      );
    }

    const record = TrainingRecordSchema.safeParse(parsed);
    if (!record.success) {
      throw new FinetuneIoError(
        `${absolute}:${index + 1} is not a valid training record:\n${JSON.stringify(record.error.issues, null, 2)}`,
      );
    }
    records.push(record.data);
  });

  return records;
}

export function groupRecords(
  records: readonly TrainingRecord[],
): Map<string, TrainingRecord[]> {
  const groups = new Map<string, TrainingRecord[]>();
  for (const record of records) {
    const key = record.metadata.groupId;
    const bucket = groups.get(key);
    if (bucket) {
      bucket.push(record);
    } else {
      groups.set(key, [record]);
    }
  }
  return groups;
}

export interface SplitResult {
  train: TrainingRecord[];
  val: TrainingRecord[];
  groups: number;
  trainGroups: number;
  valGroups: number;
}

/**
 * Deterministic, group-aware train/validation split.
 *
 * @param valFraction Fraction of state groups reserved for validation.
 * @param seed Seed for the group shuffle. The same seed and records always
 *   produce the same split.
 */
export function splitRecords(
  records: readonly TrainingRecord[],
  options: { valFraction?: number; seed?: number } = {},
): SplitResult {
  const valFraction = Math.min(0.9, Math.max(0, options.valFraction ?? 0.2));
  const seed = options.seed ?? 42;

  const groups = groupRecords(records);
  const ids = [...groups.keys()].sort();
  const random = mulberry32(seed);

  for (let index = ids.length - 1; index > 0; index -= 1) {
    const swap = Math.floor(random() * (index + 1));
    [ids[index], ids[swap]] = [ids[swap]!, ids[index]!];
  }

  const valGroupCount =
    ids.length <= 1 ? 0 : Math.max(1, Math.round(ids.length * valFraction));
  const valIds = new Set(ids.slice(0, valGroupCount));

  const train: TrainingRecord[] = [];
  const val: TrainingRecord[] = [];
  for (const id of ids) {
    const bucket = valIds.has(id) ? val : train;
    bucket.push(...(groups.get(id) ?? []));
  }

  return {
    train,
    val,
    groups: ids.length,
    trainGroups: ids.length - valGroupCount,
    valGroups: valGroupCount,
  };
}

/** One JSON object per training level, ready for Laya or a human to inspect. */
export function serializeRecord(record: TrainingRecord): string {
  return JSON.stringify(TrainingRecordSchema.parse(record));
}
