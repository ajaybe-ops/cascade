import pino, { type Logger } from "pino";
import type { Config } from "./config.js";

export function createLogger(
  level: Config["LOG_LEVEL"] = "info",
  pretty = true,
): Logger {
  return pino({
    level,
    ...(pretty
      ? {
          transport: {
            target: "pino-pretty",
            options: {
              colorize: true,
              translateTime: "HH:MM:ss",
              ignore: "pid,hostname",
            },
          },
        }
      : {}),
  });
}
