#!/usr/bin/env node
/**
 * Cross-platform "one tick" demo: starts the mock engine, waits for health,
 * runs a single orchestrator tick, then shuts the engine down.
 */
import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const tsxCli = path.join(root, "node_modules", "tsx", "dist", "cli.mjs");
const engineUrl = process.env.DECISION_ENGINE_URL ?? "http://127.0.0.1:8080";
const engineAddress = new URL(engineUrl);
const enginePort = engineAddress.port || (engineAddress.protocol === "https:" ? "443" : "80");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitForHealth(timeoutMs = 30_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${engineUrl}/healthz`);
      if (response.ok) return;
    } catch {
      // Engine not up yet.
    }
    await sleep(250);
  }
  throw new Error(`Decision engine did not become healthy at ${engineUrl}`);
}

function waitForExit(child) {
  return new Promise((resolve, reject) => {
    child.once("error", reject);
    child.once("exit", (code, signal) => resolve({ code, signal }));
  });
}

const engine = spawn(
  process.execPath,
  [tsxCli, "src/decision-engine/server.ts"],
  {
    cwd: root,
    stdio: "inherit",
    env: {
      ...process.env,
      ENGINE_HOST: engineAddress.hostname,
      ENGINE_PORT: enginePort,
      LOG_LEVEL: "warn",
      LOG_PRETTY: "false",
    },
  },
);

let engineExited = false;
engine.once("exit", () => {
  engineExited = true;
});

try {
  await waitForHealth();
  const orchestrator = spawn(
    process.execPath,
    [tsxCli, "src/orchestrator.ts", "--once", "--reset"],
    { cwd: root, stdio: "inherit", env: process.env },
  );
  const result = await waitForExit(orchestrator);
  process.exitCode = result.code ?? 1;
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  if (!engineExited) engine.kill("SIGTERM");
}
