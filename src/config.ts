import { z } from "zod";

/**
 * All runtime configuration lives here and is validated once at startup.
 * Nothing in the domain layer reads process.env directly, which keeps the
 * orchestrator and engine easy to test with explicit configuration.
 */

const booleanFromEnv = z.preprocess((value) => {
  if (typeof value !== "string") return value;
  const normalized = value.trim().toLowerCase();
  if (["1", "true", "yes", "on"].includes(normalized)) return true;
  if (["0", "false", "no", "off", ""].includes(normalized)) return false;
  return value;
}, z.boolean());

/**
 * Docker Compose and `.env.example` commonly pass optional secrets as empty
 * strings. Treat blank values as "not configured" instead of failing the
 * min-length check at startup.
 */
const optionalSecret = z.preprocess(
  (value) => (typeof value === "string" && value.trim() === "" ? undefined : value),
  z.string().min(1).optional(),
);

const ConfigSchema = z.object({
  NODE_ENV: z.enum(["development", "test", "production"]).default("development"),

  // Decision engine
  ENGINE_HOST: z.string().min(1).default("127.0.0.1"),
  ENGINE_PORT: z.coerce.number().int().min(1).max(65_535).default(8080),
  DECISION_ENGINE_API_KEY: optionalSecret,

  // Orchestrator / client
  DECISION_ENGINE_URL: z.url().default("http://127.0.0.1:8080"),
  DECISION_MODEL: z.string().min(1).default("convaiinnovations/laya"),
  REQUEST_TIMEOUT_MS: z.coerce.number().int().min(500).max(120_000).default(15_000),
  ENGINE_MAX_RETRIES: z.coerce.number().int().min(0).max(5).default(2),

  // Local Laya adapter (fine-tuned checkpoint + laya-serve)
  LAYA_ADAPTER_PATH: z.string().min(1).default("./finetune-output/cascade-laya"),
  LAYA_BASE_URL: z.url().default("http://127.0.0.1:8000"),
  LAYA_PROTOCOL: z.enum(["auto", "openai", "native"]).default("auto"),
  LAYA_API_KEY: optionalSecret,
  LAYA_TIMEOUT_MS: z.coerce.number().int().min(500).max(600_000).default(60_000),
  LAYA_FALLBACK_TO_MOCK: booleanFromEnv.default(true),
  LAYA_ADAPTER_REQUIRED: booleanFromEnv.default(false),

  // Fine-tuning pipeline
  FINETUNE_DATA_DIR: z.string().min(1).default("./finetune-data"),
  FINETUNE_OUTPUT_DIR: z.string().min(1).default("./finetune-output"),

  // World model
  DATABASE_PATH: z.string().min(1).default("./data/cascade.db"),

  // Loop
  TICK_INTERVAL_MS: z.coerce.number().int().min(250).max(3_600_000).default(3_000),
  DEMO_TICKS: z.coerce.number().int().min(0).max(100_000).default(18),
  SEED: z.coerce.number().int().min(0).max(2 ** 31 - 1).default(42),

  // Guardrails
  HUMAN_REVIEW_THRESHOLD: z.coerce.number().min(0).max(1).default(0.8),
  MIN_ACTION_CONFIDENCE: z.coerce.number().min(0).max(1).default(0.4),
  MIN_SAFETY_PROBABILITY: z.coerce.number().min(0).max(1).default(0.6),
  CRITICAL_SEVERITY_SCORE: z.coerce.number().min(0).max(1).default(0.7),
  ACTION_COOLDOWN_TICKS: z.coerce.number().int().min(0).max(100).default(2),
  HIGH_RISK_COOLDOWN_TICKS: z.coerce.number().int().min(0).max(100).default(4),

  // Logging
  LOG_LEVEL: z.enum(["fatal", "error", "warn", "info", "debug", "trace", "silent"]).default("info"),
  LOG_PRETTY: booleanFromEnv.default(true),
});

export type Config = z.infer<typeof ConfigSchema>;

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  const parsed = ConfigSchema.safeParse(env);
  if (!parsed.success) {
    const details = z.prettifyError(parsed.error);
    throw new Error(`Invalid environment configuration:\n${details}`);
  }
  return parsed.data;
}

/** Guardrail settings passed explicitly to the deterministic policy layer. */
export interface GuardrailConfig {
  humanReviewThreshold: number;
  minActionConfidence: number;
  minSafetyProbability: number;
  criticalSeverityScore: number;
  actionCooldownTicks: number;
  highRiskCooldownTicks: number;
}

export function guardrailsFromConfig(config: Config): GuardrailConfig {
  return {
    humanReviewThreshold: config.HUMAN_REVIEW_THRESHOLD,
    minActionConfidence: config.MIN_ACTION_CONFIDENCE,
    minSafetyProbability: config.MIN_SAFETY_PROBABILITY,
    criticalSeverityScore: config.CRITICAL_SEVERITY_SCORE,
    actionCooldownTicks: config.ACTION_COOLDOWN_TICKS,
    highRiskCooldownTicks: config.HIGH_RISK_COOLDOWN_TICKS,
  };
}
