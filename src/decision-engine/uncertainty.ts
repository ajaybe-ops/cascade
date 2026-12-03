/**
 * Small, dependency-free uncertainty helpers.
 *
 * NCM refines a sample level by level. Cascade cannot measure the entropy of
 * the same token sequence at every level (the questions differ), but it can
 * measure how concentrated each level's answer distribution is. Normalized
 * entropy gives us a comparable 0..1 "uncertainty" score for the trajectory.
 */

export function entropyBits(probabilities: Record<string, number>): number {
  let entropy = 0;
  for (const probability of Object.values(probabilities)) {
    if (probability > 0) {
      entropy -= probability * Math.log2(probability);
    }
  }
  return entropy;
}

/** Entropy divided by the maximum possible entropy for this option count. */
export function normalizedEntropy(probabilities: Record<string, number>): number {
  const count = Object.keys(probabilities).length;
  if (count <= 1) return 0;
  return Math.min(1, entropyBits(probabilities) / Math.log2(count));
}

export function topProbability(probabilities: Record<string, number>): number {
  return Math.max(0, ...Object.values(probabilities));
}

/**
 * Soft gate inspired by NCM's soft decisions: instead of a hard argmax, the
 * caller can ask for the expected probability mass above a threshold. This is
 * deliberately a read-only view of the distribution; the deterministic policy
 * layer decides whether the action may execute.
 */
export function massAbove(
  probabilities: Record<string, number>,
  threshold: number,
): number {
  return Object.values(probabilities)
    .filter((probability) => probability >= threshold)
    .reduce((sum, probability) => sum + probability, 0);
}

export function formatProbability(value: number): string {
  return value.toFixed(2);
}

/** ASCII meter, kept portable across Windows terminals. */
export function meter(value: number, width = 10): string {
  const clamped = Math.min(1, Math.max(0, value));
  const filled = Math.round(clamped * width);
  return `[${"#".repeat(filled)}${"-".repeat(width - filled)}]`;
}
