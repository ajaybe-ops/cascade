import "dotenv/config";
import path from "node:path";
import { pathToFileURL } from "node:url";
import type { Logger } from "pino";
import { applyAction } from "./actions/apply.js";
import {
  guardrailsFromConfig,
  loadConfig,
  type Config,
  type GuardrailConfig,
} from "./config.js";
import {
  runCascade,
  type CascadeRun,
  type DecisionClient,
} from "./decision-engine/cascade.js";
import { DecisionEngineClient } from "./decision-engine/client.js";
import { createLogger } from "./logger.js";
import {
  decidePolicy,
  reconcileSeverity,
  type PolicyOutcome,
} from "./policy.js";
import { renderBanner, renderTrajectory } from "./ui/trajectory.js";
import {
  createInitialWorldState,
  type WorldState,
} from "./world-model/schema.js";
import { WorldSimulator } from "./world-model/simulator.js";
import { WorldModelStore } from "./world-model/store.js";

/**
 * Orchestrator — the closed loop.
 *
 *   simulate telemetry -> validate state -> coarse-to-fine typed decisions
 *   -> deterministic policy -> world effect -> persist trajectory -> repeat
 *
 * Run with `npm run start:demo`, `npm run start:orchestrator`, or `--once`.
 */

export interface TickDependencies {
  store: WorldModelStore;
  client: DecisionClient;
  simulator: WorldSimulator;
  guardrails: GuardrailConfig;
  logger: Logger;
  now?: () => Date;
}

export interface TickResult {
  tick: number;
  before: WorldState;
  after: WorldState;
  cascade: CascadeRun;
  policy: PolicyOutcome;
  actionSummary: string;
  driftEvents: string[];
  severityChange?: {
    from: WorldState["incidentSeverity"];
    to: WorldState["incidentSeverity"];
  };
}

/**
 * Runs exactly one full State -> Decision -> Action -> State cycle.
 * Exported so integration tests and future triggers (webhooks, state-change
 * subscriptions) can reuse the same loop body.
 */
export async function executeTick(
  tick: number,
  deps: TickDependencies,
): Promise<TickResult> {
  const now = deps.now ?? (() => new Date());
  const snapshot = deps.store.getSnapshot();

  // 1. Advance the environment. A real deployment would ingest telemetry here.
  const simulation = deps.simulator.simulate(snapshot.state, tick);
  const drifted = deps.store.setState(simulation.state, {
    tick,
    action: "environment_drift",
    reason:
      simulation.events.length > 0
        ? simulation.events.join("; ")
        : "telemetry refresh",
  });
  let state = drifted.state;

  // 2. Coarse-to-fine typed decisions: 3 calls, 7 questions, all validated.
  const cascade = await runCascade(deps.client, state, {
    tick,
    stateRevision: drifted.revision,
    now,
  });

  // 3. Reconcile the world model with the severity Score answer.
  const severity = reconcileSeverity(
    state.incidentSeverity,
    cascade.summary.severityScore,
    cascade.summary.severityLevelCount,
    deps.guardrails.criticalSeverityScore,
  );
  let severityChange: TickResult["severityChange"];
  if (severity.changed) {
    severityChange = { from: state.incidentSeverity, to: severity.severity };
    state = deps.store.setState(
      { ...state, incidentSeverity: severity.severity, updatedAt: now().toISOString() },
      {
        tick,
        action: "reconcile_severity",
        reason: `Score ${cascade.summary.severityScore.toFixed(2)} -> ${severity.severity} (normalized ${severity.normalizedScore.toFixed(2)})`,
      },
    ).state;
  }

  // 4. Deterministic application policy: the model proposes, code disposes.
  const policy = decidePolicy({
    state,
    summary: cascade.summary,
    guardrails: deps.guardrails,
    currentTick: tick,
    lastExecutedTick: (action) => deps.store.lastExecutedActionTick(action),
  });

  // Avoid flooding the human queue when the same escalation persists for many
  // ticks. A review item (or a page) is created at most once per cooldown.
  const lastHumanTouch = deps.store.lastHumanReviewTick();
  const reviewQueued =
    policy.queueHumanReview &&
    (lastHumanTouch === null ||
      tick - lastHumanTouch >= deps.guardrails.actionCooldownTicks);

  if (reviewQueued) {
    state = deps.store.setState(
      { ...state, humanReviewQueue: state.humanReviewQueue + 1, updatedAt: now().toISOString() },
      {
        tick,
        action: "queue_human_review",
        reason: policy.reason,
      },
    ).state;
    deps.store.recordAction({
      tick,
      action: "queue_human_review",
      mode: "review",
      reason: policy.reason,
    });
  }

  const effectivePolicy: PolicyOutcome =
    reviewQueued === policy.queueHumanReview
      ? policy
      : { ...policy, queueHumanReview: reviewQueued };

  const beforeAction = state;

  // 5. Apply the typed action to the world model and persist the transition.
  const effect = applyAction(policy.action, state, { now });
  const persisted = deps.store.setState(effect.state, {
    tick,
    action: policy.action,
    reason: policy.reason,
  });
  deps.store.recordAction({
    tick,
    action: policy.action,
    mode: policy.mode,
    reason: policy.reason,
    detail: effect.summary,
  });

  // 6. Persist the full decision trajectory for audit and replay.
  deps.store.recordDecisionRun({
    tick,
    stateRevision: cascade.stateRevision,
    trajectory: cascade,
    finalAction: effectivePolicy.action,
  });

  return {
    tick,
    before: beforeAction,
    after: persisted.state,
    cascade,
    policy: effectivePolicy,
    actionSummary: effect.summary,
    driftEvents: simulation.events,
    ...(severityChange ? { severityChange } : {}),
  };
}

async function main(): Promise<void> {
  const config = loadConfig();
  const logger = createLogger(config.LOG_LEVEL, config.LOG_PRETTY);
  const guardrails = guardrailsFromConfig(config);
  const reset = process.argv.includes("--reset");
  const once = process.argv.includes("--once");

  const store = new WorldModelStore(config.DATABASE_PATH);
  const initial = createInitialWorldState();
  if (reset) {
    store.reset(initial);
    logger.info({ database: config.DATABASE_PATH }, "World reset");
  } else {
    store.initialize(initial);
  }

  const client = new DecisionEngineClient({
    baseUrl: config.DECISION_ENGINE_URL,
    model: config.DECISION_MODEL,
    ...(config.DECISION_ENGINE_API_KEY
      ? { apiKey: config.DECISION_ENGINE_API_KEY }
      : {}),
    timeoutMs: config.REQUEST_TIMEOUT_MS,
    maxRetries: config.ENGINE_MAX_RETRIES,
  });
  const simulator = new WorldSimulator(config.SEED);
  const deps: TickDependencies = {
    store,
    client,
    simulator,
    guardrails,
    logger,
  };

  if (config.LOG_PRETTY) {
    process.stdout.write(
      renderBanner({
        engineUrl: config.DECISION_ENGINE_URL,
        model: config.DECISION_MODEL,
        databasePath: config.DATABASE_PATH,
        tickIntervalMs: config.TICK_INTERVAL_MS,
      }),
    );
  } else {
    logger.info(
      {
        engineUrl: config.DECISION_ENGINE_URL,
        model: config.DECISION_MODEL,
        databasePath: config.DATABASE_PATH,
      },
      "Cascade starting",
    );
  }

  let stopped = false;
  let timer: NodeJS.Timeout | undefined;
  let tick = 1;
  let consecutiveFailures = 0;
  let outageReviewQueued = false;
  let lastTickSucceeded = true;

  const handleFailure = (error: unknown): void => {
    consecutiveFailures += 1;
    logger.error(
      { err: error, tick, consecutiveFailures },
      "Decision tick failed; no action was applied",
    );

    if (consecutiveFailures >= 3 && !outageReviewQueued) {
      outageReviewQueued = true;
      try {
        const state = store.getState();
        store.setState(
          { ...state, humanReviewQueue: state.humanReviewQueue + 1 },
          {
            tick,
            action: "queue_human_review",
            reason: "Decision engine unavailable for 3 consecutive ticks",
          },
        );
        store.recordAction({
          tick,
          action: "queue_human_review",
          mode: "review",
          reason: "Decision engine unavailable for 3 consecutive ticks",
        });
      } catch (storeError) {
        logger.error({ err: storeError }, "Could not queue human review");
      }
      logger.fatal(
        "ALERT: decision engine unavailable; automation paused and human review queued",
      );
    }
  };

  const render = (result: TickResult): void => {
    logger.info(
      {
        tick: result.tick,
        situation: result.cascade.summary.situation,
        posture: result.cascade.summary.posture,
        severity: result.cascade.summary.severityLabel,
        needsHuman: Number(result.cascade.summary.needsHuman.toFixed(3)),
        action: result.policy.action,
        mode: result.policy.mode,
        errorRateBefore: result.before.errorRate,
        errorRateAfter: result.after.errorRate,
        blockedHighRisk: result.policy.blockedHighRisk,
      },
      "decision",
    );

    if (
      result.policy.humanEscalation &&
      (result.policy.queueHumanReview || result.policy.action === "page_oncall")
    ) {
      logger.warn(
        { tick: result.tick, needsHuman: result.cascade.summary.needsHuman },
        "ALERT: Escalating to human",
      );
    }
    if (result.policy.blockedHighRisk) {
      logger.warn(
        { tick: result.tick, proposed: result.policy.proposedAction },
        "High-risk action blocked by deterministic guardrail",
      );
    }

    if (config.LOG_PRETTY) {
      process.stdout.write(
        `${renderTrajectory({
          run: result.cascade,
          policy: result.policy,
          before: result.before,
          after: result.after,
          actionSummary: result.actionSummary,
          driftEvents: result.driftEvents,
          ...(result.severityChange ? { severityChange: result.severityChange } : {}),
        })}\n\n`,
      );
    }
  };

  const runTick = async (): Promise<void> => {
    try {
      const result = await executeTick(tick, deps);
      consecutiveFailures = 0;
      outageReviewQueued = false;
      lastTickSucceeded = true;
      render(result);
    } catch (error) {
      lastTickSucceeded = false;
      handleFailure(error);
    }
  };

  let finished = false;
  const finish = (code = 0): void => {
    if (finished) return;
    finished = true;
    stopped = true;
    if (timer) clearTimeout(timer);
    try {
      logger.info(
        {
          state: store.getState(),
          recentActions: store.recentActions(5).map((action) => ({
            tick: action.tick,
            action: action.action,
            mode: action.mode,
          })),
        },
        "Cascade stopped",
      );
    } finally {
      store.close();
    }
    process.exitCode = code;
    logger.flush();
    // Give pino's transport worker a moment to drain before the event loop ends.
    setTimeout(() => process.exit(code), 100).unref();
  };

  const schedule = (): void => {
    if (stopped) return;

    if (once) {
      void runTick().then(() => finish(lastTickSucceeded ? 0 : 1));
      return;
    }

    timer = setTimeout(() => {
      if (stopped) return;
      tick += 1;
      void runTick().then(() => {
        if (config.DEMO_TICKS > 0 && tick >= config.DEMO_TICKS) {
          finish(lastTickSucceeded ? 0 : 1);
        } else {
          schedule();
        }
      });
    }, config.TICK_INTERVAL_MS);
  };

  process.once("SIGINT", () => {
    logger.warn("SIGINT received; stopping");
    finish(0);
  });
  process.once("SIGTERM", () => {
    logger.warn("SIGTERM received; stopping");
    finish(0);
  });

  logger.info({ ticks: config.DEMO_TICKS || "infinite" }, "Starting cascade loop");
  await runTick();
  if (once || (config.DEMO_TICKS > 0 && tick >= config.DEMO_TICKS)) {
    finish(lastTickSucceeded ? 0 : 1);
  } else {
    schedule();
  }
}

const entry = process.argv[1];
if (entry && import.meta.url === pathToFileURL(path.resolve(entry)).href) {
  main().catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
