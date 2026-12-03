import type {
  Answer,
  AnswersFor,
  ChoiceAnswer,
  NoulAnswer,
  NoulQuestion,
  Question,
  QuestionMap,
  ScoreAnswer,
  ScoreQuestion,
  ChoiceQuestion,
} from "./contracts.js";
import {
  IMPACT_RANK,
  SEVERITY_RANK,
  type WorldState,
} from "../world-model/schema.js";

/**
 * Deterministic, explainable stand-in for a local Laya/TypeSafe model.
 *
 * This file is intentionally the ONLY place with mock decision heuristics.
 * Replace it with a real model call by pointing DECISION_ENGINE_URL at a local
 * Laya server (`laya-serve`) that implements /v1/systemone (see README
 * "Replacing the mock with local Laya"). The rest of Cascade does not change.
 */

export interface MockModelOptions {
  now?: () => Date;
  /** Lower temperature = sharper distributions. */
  choiceTemperature?: number;
}

interface Signals {
  risk: number;
  severity: number;
  impact: number;
  errorPressure: number;
  blastRadius: number;
  recentDeploy: boolean;
  deployAgeMinutes: number;
}

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value));

function seededUnit(seed: string): number {
  let hash = 2_166_136_261;
  for (let index = 0; index < seed.length; index += 1) {
    hash ^= seed.charCodeAt(index);
    hash = Math.imul(hash, 16_777_619);
  }
  return ((hash >>> 0) % 100_000) / 100_000;
}

function jitter(seed: string, amplitude = 0.025): number {
  return (seededUnit(seed) - 0.5) * 2 * amplitude;
}

function softmax(affinities: Record<string, number>, temperature: number): Record<string, number> {
  const entries = Object.entries(affinities);
  const max = Math.max(...entries.map(([, value]) => value));
  const weights = entries.map(([key, value]) => [key, Math.exp((value - max) / temperature)] as const);
  const total = weights.reduce((sum, [, weight]) => sum + weight, 0);
  const probabilities: Record<string, number> = {};
  for (const [key, weight] of weights) {
    probabilities[key] = weight / total;
  }
  return probabilities;
}

function questionText(question: Question): string {
  return `${question.type} ${JSON.stringify(question.instructions)}`.toLowerCase();
}

function optionKey(name: string): string {
  return name.trim().toLowerCase().replace(/[\s-]+/g, "_");
}

export class MockDecisionModel {
  private readonly now: () => Date;
  private readonly defaultTemperature: number;

  constructor(options: MockModelOptions = {}) {
    this.now = options.now ?? (() => new Date());
    this.defaultTemperature = options.choiceTemperature ?? 0.22;
  }

  answer<Q extends QuestionMap>(state: WorldState, questions: Q): AnswersFor<Q> {
    const answers: Record<string, Answer> = {};
    for (const [id, question] of Object.entries(questions)) {
      answers[id] = this.answerOne(state, id, question);
    }
    return answers as AnswersFor<Q>;
  }

  private answerOne(state: WorldState, id: string, question: Question): Answer {
    switch (question.type) {
      case "choice":
        return this.answerChoice(state, id, question);
      case "score":
        return this.answerScore(state, id, question);
      case "noul":
        return this.answerNoul(state, id, question);
    }
  }

  private signals(state: WorldState): Signals {
    const severity = SEVERITY_RANK[state.incidentSeverity] / 3;
    const impact = IMPACT_RANK[state.customerImpact] / 2;
    const errorPressure = clamp01(state.errorRate / 0.2);
    const blastRadius = clamp01(state.affectedServices.length / 4);
    const alertPressure = clamp01(state.pendingAlerts / 8);
    const statusPressure =
      state.systemStatus === "outage" ? 0.75 : state.systemStatus === "degraded" ? 0.35 : 0;

    const risk = clamp01(
      severity * 0.32 +
        errorPressure * 0.28 +
        impact * 0.18 +
        alertPressure * 0.08 +
        blastRadius * 0.06 +
        statusPressure * 0.08,
    );

    const deployAgeMinutes = Math.max(
      0,
      (this.now().getTime() - Date.parse(state.lastDeployTimestamp)) / 60_000,
    );

    return {
      risk,
      severity,
      impact,
      errorPressure,
      blastRadius,
      recentDeploy: deployAgeMinutes < 45,
      deployAgeMinutes,
    };
  }

  /* ---------------------------------------------------------------------- */
  /* Choice                                                                  */
  /* ---------------------------------------------------------------------- */

  private answerChoice(state: WorldState, id: string, question: ChoiceQuestion): ChoiceAnswer {
    const signals = this.signals(state);
    const text = questionText(question);
    const temperature =
      /action|next_step|remediat/.test(id) || /action/.test(text)
        ? 0.14
        : /posture|response/.test(id)
          ? 0.2
          : this.defaultTemperature;

    const affinities: Record<string, number> = {};
    for (const option of Object.keys(question.criteria)) {
      // Do not clamp to 1 here: softmax only cares about relative affinity.
      affinities[option] = Math.max(
        0,
        this.optionAffinity(state, id, option, signals) +
          jitter(`${state.incidentId}:${id}:${option}:${state.updatedAt}`),
      );
    }

    const probabilities = softmax(affinities, temperature);
    const choice = Object.entries(probabilities).sort((a, b) => b[1] - a[1])[0]?.[0];
    if (!choice) {
      throw new Error(`Choice question "${id}" has no options`);
    }

    return {
      type: "choice",
      choice,
      probabilities,
      confidence: probabilities[choice] ?? 0,
    };
  }

  private optionAffinity(
    state: WorldState,
    questionId: string,
    option: string,
    signals: Signals,
  ): number {
    const key = optionKey(option);

    if (/situation|state|scenario/.test(questionId)) {
      switch (key) {
        case "steady":
        case "stable":
        case "normal":
          return (1 - signals.risk) * (state.systemStatus === "healthy" ? 1.3 : 0.8) + 0.05;
        case "degrading":
        case "degraded":
          return (
            (state.systemStatus === "degraded" ? 0.55 : 0.15) +
            signals.errorPressure * 0.55
          );
        case "outage":
        case "down":
          return state.systemStatus === "outage" ? 1.35 : signals.risk * 0.35;
        case "recovering":
        case "recovery":
          // Recovery needs evidence (a freeze/rollback), not merely a low error
          // rate, otherwise a fresh spike gets misclassified as recovery.
          return state.deployFreeze && state.errorRate < 0.12
            ? 0.55 + (1 - signals.errorPressure) * 0.35
            : state.systemStatus === "healthy" && signals.errorPressure < 0.2
              ? 0.4
              : 0.05;
        default:
          break;
      }
    }

    if (/posture|response/.test(questionId)) {
      switch (key) {
        case "monitor":
        case "observe":
          return 1 - signals.risk * 0.9;
        case "mitigate":
        case "remediate":
          return 0.25 + signals.risk * 0.9;
        case "escalate":
        case "page":
          return Math.pow(signals.risk, 1.4) + signals.impact * 0.25 + signals.severity * 0.15;
        default:
          break;
      }
    }

    switch (key) {
      case "observe":
        return 1 - signals.risk * 0.85;
      case "monitor":
        return 1 - signals.risk * 0.6;
      case "close_incident":
        return state.systemStatus === "healthy" && state.errorRate < 0.03
          ? 0.95
          : 0.05 + (1 - signals.risk) * 0.2;
      case "communicate":
        return signals.impact > 0 ? 0.5 + signals.impact * 0.35 : 0.15;
      case "scale_out":
        return 0.18 + signals.errorPressure * 0.7 + signals.blastRadius * 0.15;
      case "restart_service":
        return 0.2 + signals.risk * 0.55;
      case "rollback_deploy":
        return signals.recentDeploy
          ? 0.4 + signals.risk * 0.6
          : 0.1 + signals.risk * 0.25;
      case "freeze_deploys":
        return signals.recentDeploy || signals.risk > 0.4
          ? 0.5 + signals.risk * 0.3
          : 0.08;
      case "page_oncall":
      case "escalate_to_human":
      case "escalate":
        return 0.1 + signals.risk * 0.95 + signals.severity * 0.2;
      default:
        break;
    }

    // Generic fallbacks for options we do not know: "high"/"critical"/"yes"
    // lean toward risk, "low"/"none"/"no" lean away from it.
    if (/(critical|severe|high|urgent|outage|widespread|yes|true|approve)/.test(key)) {
      return signals.risk;
    }
    if (/(low|none|calm|healthy|no|false|steady|normal)/.test(key)) {
      return 1 - signals.risk;
    }
    return 0.45 + jitter(option, 0.1);
  }

  /* ---------------------------------------------------------------------- */
  /* Score                                                                   */
  /* ---------------------------------------------------------------------- */

  private answerScore(state: WorldState, id: string, question: ScoreQuestion): ScoreAnswer {
    const signals = this.signals(state);
    const text = questionText(question);

    let target = signals.risk * (question.criteria.length - 1);
    if (/urgency|urgent/.test(text)) {
      target = clamp01(signals.risk * 0.9 + signals.impact * 0.1) * (question.criteria.length - 1);
    } else if (/confidence|quality|health/.test(text)) {
      target = (1 - signals.risk) * (question.criteria.length - 1);
    }

    target += jitter(`${state.incidentId}:${id}:${state.updatedAt}`, 0.08);

    const sigma = 0.6;
    const weights = question.criteria.map((_, index) =>
      Math.exp(-Math.pow(index - target, 2) / (2 * sigma * sigma)),
    );
    const total = weights.reduce((sum, weight) => sum + weight, 0);

    const probabilities: Record<string, number> = {};
    let weightedScore = 0;
    question.criteria.forEach((_, index) => {
      const probability = (weights[index] ?? 0) / total;
      probabilities[String(index)] = probability;
      weightedScore += index * probability;
    });

    const legend: Record<string, string> = {};
    question.criteria.forEach((description, index) => {
      legend[String(index)] =
        typeof description === "string" ? description : JSON.stringify(description);
    });

    return {
      type: "score",
      score: Math.min(question.criteria.length - 1, Math.max(0, weightedScore)),
      legend,
      probabilities,
      confidence: Math.max(...Object.values(probabilities)),
    };
  }

  /* ---------------------------------------------------------------------- */
  /* Noul                                                                    */
  /* ---------------------------------------------------------------------- */

  private answerNoul(state: WorldState, id: string, question: NoulQuestion): NoulAnswer {
    const signals = this.signals(state);
    const text = `${id} ${questionText(question)}`;
    let probability: number;

    // Safety is checked first: a safety question often mentions "human
    // approval", which would otherwise be misread as a needs-human question.
    if (/safe|automat|execute|remediat|rollback|restart/.test(text)) {
      probability = 1 - signals.risk * 0.55;
    } else if (/human|escalat|review|approve|page|commander|takeover/.test(text)) {
      // The mock deliberately makes "needs human" fire hard once the error
      // rate crosses 5%, mirroring the behaviour required by the demo spec.
      probability =
        state.errorRate > 0.05
          ? 0.78 +
            state.errorRate * 0.6 +
            signals.severity * 0.06 +
            signals.impact * 0.05
          : 0.22 + signals.risk * 0.35;
    } else if (/customer|impact|refund|affect|visible/.test(text)) {
      probability = signals.risk * 0.85 + signals.impact * 0.15;
    } else if (/urgent|immediate|now|time.?sensitive/.test(text)) {
      probability = Math.max(signals.risk, state.errorRate > 0.05 ? 0.7 + state.errorRate : 0);
    } else if (/freeze|deploy|ship/.test(text)) {
      probability = signals.recentDeploy && signals.risk > 0.35 ? 0.8 : 0.15 + signals.risk * 0.2;
    } else {
      probability = signals.risk;
    }

    probability += jitter(`${state.incidentId}:${id}:${state.updatedAt}`, 0.02);
    return { type: "noul", noul: clamp01(probability) };
  }
}
