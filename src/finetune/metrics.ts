/**
 * Evaluation metrics for typed decisions.
 *
 * These are deliberately small, dependency-free, and shared by the exporter's
 * manifest and the adapter comparison. They score the three answer types the
 * decision contract exposes:
 *
 *   choice -> top-1 accuracy over the criteria keys
 *   score  -> mean absolute error on the ordered level
 *   noul   -> expected calibration error of the yes-probability
 *
 * Policy action consistency is separate: it asks whether two decision engines
 * drive the same deterministic policy to the same executable action.
 */

export interface ChoicePair {
  expected: string;
  predicted: string;
}

export interface ScorePair {
  expected: number;
  predicted: number;
}

export interface NoulPair {
  expected: boolean;
  probability: number;
}

export interface ActionPair {
  reference: string;
  predicted: string;
}

export function mean(values: readonly number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export function choiceAccuracy(pairs: readonly ChoicePair[]): number {
  return mean(pairs.map((pair) => (pair.expected === pair.predicted ? 1 : 0)));
}

export function scoreMae(pairs: readonly ScorePair[]): number {
  return mean(pairs.map((pair) => Math.abs(pair.expected - pair.predicted)));
}

/**
 * Expected calibration error for a binary event.
 *
 * Confidence is the probability the model assigns to its own prediction
 * (`max(p, 1 - p)`), and correctness is whether that predicted class matches the
 * label. A confidently wrong answer therefore contributes a large gap. Bins are
 * equal-width over `[0, 1]`; a pair lands in `bin = floor(confidence * bins)`
 * clamped to the last bin.
 */
export function binaryEce(
  pairs: readonly NoulPair[],
  bins = 10,
): { ece: number; binCount: number } {
  if (pairs.length === 0) return { ece: 0, binCount: 0 };

  const width = 1 / bins;
  const totals = Array.from({ length: bins }, () => ({
    count: 0,
    confidence: 0,
    correct: 0,
  }));

  for (const pair of pairs) {
    const confidence = Math.min(
      1,
      Math.max(0, Math.max(pair.probability, 1 - pair.probability)),
    );
    const correct = (pair.probability >= 0.5) === pair.expected ? 1 : 0;
    const index = Math.min(bins - 1, Math.floor(confidence / width));
    const bin = totals[index]!;
    bin.count += 1;
    bin.confidence += confidence;
    bin.correct += correct;
  }

  let ece = 0;
  let binCount = 0;
  for (const bin of totals) {
    if (bin.count === 0) continue;
    binCount += 1;
    const averageConfidence = bin.confidence / bin.count;
    const accuracy = bin.correct / bin.count;
    ece += (bin.count / pairs.length) * Math.abs(accuracy - averageConfidence);
  }

  return { ece, binCount };
}

export function actionConsistency(pairs: readonly ActionPair[]): number {
  return mean(pairs.map((pair) => (pair.reference === pair.predicted ? 1 : 0)));
}

export function round(value: number, digits = 4): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

export function formatMetric(value: number, digits = 3): string {
  return value.toFixed(digits);
}
