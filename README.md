# Cascade

**A world model-aware decision layer with coarse-to-fine typed cascades.**

[![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Node.js](https://img.shields.io/badge/Node.js-20%2B-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Tests](https://img.shields.io/badge/tests-55%20passing-brightgreen)](#testing--verification)
[![Build](https://img.shields.io/badge/build-passing-brightgreen)](#testing--verification)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](#docker)

Cascade bridges Jev's typesafe-ai paradigm and real stateful agents. Instead of
asking a model for prose and parsing it afterward, Cascade asks typed `choice`,
`score`, and `noul` questions over validated state, then lets deterministic
application code decide what may execute. The default engine is a local mock
Laya server implementing the same `POST /v1/systemone` contract as the real
Laya/TypeSafe server, so replacing the mock requires no application changes.

> **Status:** The core system, demo, and test suite are verified. Docker and
> Compose are authored and YAML-validated, but were **not built** on the
> authoring machine because Docker was unavailable. See [Docker](#docker).

---

## Why Cascade?

- **Typed decisions for software, not chat.** The model returns structured
  answers with probabilities and confidence, not text that has to be repaired or
  guessed at by the caller. This follows the Jev typesafe-ai philosophy: define
  the answer space before the request, then consume the answer directly.
- **A real stateful world model.** Every fact available to the decision layer
  lives in a strict Zod-validated state, persisted in SQLite with revisions,
  transitions, actions, and full decision trajectories for audit.
- **Cost-efficient coarse-to-fine evaluation.** A small sketch narrows the
  situation first. The coarse posture and severity then prune the typed action
  space before the fine action request, avoiding an unbounded decision surface.
- **Deterministic safety gates.** The model proposes; application code disposes.
  Confidence floors, safety probabilities, cooldowns, escalation rules, and
  severity hysteresis are ordinary TypeScript, testable independently of the
  model.

Cascade is an independent reference implementation inspired by the
[typesafe-ai](https://github.com/jev-ai/typesafe-ai) project, not an official Jev
product.

---

## Features

| Subsystem | Responsibility | Status |
| --- | --- | --- |
| **World Model** | Strict Zod state, SQLite persistence, optimistic revisions, transitions, actions, and decision-run audit tables. | ✅ Verified |
| **Decision Engine** | Express mock Laya server implementing `POST /v1/systemone` with `choice`, `score`, and `noul` answers, health checks, auth, and strict validation. | ✅ Verified |
| **Cascade** | Three coarse-to-fine levels, seven typed questions, and a pruned L3 action space. | ✅ Verified |
| **Policy Layer** | Confidence floors, safety gates, cooldowns, human-review deduplication, severity reconciliation, and hysteresis. | ✅ Verified |
| **Orchestrator** | State → Decision → Policy → Action → State loop with logging, failure handling, `--once`, `--reset`, and correct exit codes. | ✅ Verified |
| **Demo Tooling** | `start:demo`, `demo:once`, cross-platform scripts, compiled production entry points, and documentation. | ✅ Verified |
| **Fine-Tuning** | Grouped JSONL export from history + synthetic teacher labels, LoRA trainer with temperature scaling, merged Laya checkpoint, and mock-vs-adapter evaluation. | ✅ TypeScript pipeline verified; Python training needs Laya's ML stack |
| **Docker / Compose** | Multi-stage image, two services, health check, and persistent SQLite volume. | 🟡 Docker pending |

---

## Quick Start

### Prerequisites

- **Node.js 20+** — the package declares `>=20.11`; the verified environment
  uses Node 24.
- **npm 10+** — the verified environment uses npm 11.
- A C++ toolchain is only needed if `better-sqlite3` has no prebuilt binary for
  your platform.

### Clone and install

Replace `your-org` with the GitHub account or organization that owns the
repository.

#### Bash

```bash
git clone https://github.com/your-org/cascade.git
cd cascade
npm ci
npm run demo:once
npm run start:demo
```

`demo:once` starts the mock engine, runs one tick, and shuts both processes
down. `start:demo` resets the world and runs 18 ticks.

#### PowerShell

```powershell
git clone https://github.com/your-org/cascade.git
Set-Location .\cascade
npm ci
npm run demo:once
npm run start:demo
```

### Faster demo cadence

The demo defaults to 3 seconds per tick and 18 ticks. For a fast local loop:

#### Bash

```bash
TICK_INTERVAL_MS=250 DEMO_TICKS=18 npm run start:demo
```

#### PowerShell

```powershell
$env:TICK_INTERVAL_MS="250"; $env:DEMO_TICKS="18"; npm run start:demo
```

`TICK_INTERVAL_MS` has a validated minimum of `250`. Set `DEMO_TICKS=0` to run
until interrupted. Copy `.env.example` to `.env` to persist overrides.

---

## Architecture

### Closed loop

```mermaid
graph TD
    A[Telemetry / Incident Webhook] --> B[(World State<br/>SQLite)]
    B --> C[L1 Sketch<br/>situation · posture · customer risk]
    C --> D[L2 Refine<br/>severity · needs human]
    D --> E[L3 Act<br/>next action · automation safety]
    E --> F[Policy Layer<br/>confidence · safety · cooldowns]
    F --> G[Typed Action]
    G --> H[(Updated State<br/>transition + audit)]
    H --> B
```

> **Implementation note:** the source uses zero-based keys (`l0`, `l1`, `l2`).
> This README numbers the three stages **L1 → L2 → L3** for readability.
> `src/decision-engine/cascade.ts` is the source of truth.

The important boundary is between the fine decision and the policy layer. The
model may return a probability distribution over actions, but it never executes
anything. `policy.ts` is ordinary TypeScript with explicit thresholds,
cooldowns, and escalation rules.

### Source layout

```text
cascade/
├── src/
│   ├── actions/
│   │   └── apply.ts              # typed action -> world effect
│   ├── decision-engine/
│   │   ├── cascade.ts            # L1 / L2 / L3 typed cascade
│   │   ├── client.ts             # retrying typed HTTP client
│   │   ├── contracts.ts          # TypeSafe/Jev Zod schemas + normalization
│   │   ├── laya-client.ts        # OpenAI/native Laya adapter + mock fallback
│   │   ├── mock-client.ts        # in-process mock DecisionClient
│   │   ├── mock-model.ts         # deterministic mock Laya heuristics
│   │   ├── server.ts             # Express mock engine + adapter proxy
│   │   └── uncertainty.ts        # entropy meters
│   ├── finetune/
│   │   ├── export.ts             # history + synthetic JSONL export
│   │   ├── evaluate.ts           # mock vs adapter comparison
│   │   ├── io.ts                 # JSONL I/O + grouped split
│   │   ├── metrics.ts            # accuracy / MAE / ECE / action consistency
│   │   └── schema.ts             # Laya training-record contract
│   ├── ui/
│   │   └── trajectory.ts         # ASCII trajectory renderer
│   ├── world-model/
│   │   ├── actions.ts            # action catalog + posture pruning
│   │   ├── schema.ts             # strict world-state contract
│   │   ├── simulator.ts          # deterministic telemetry dynamics
│   │   └── store.ts              # SQLite state + audit tables
│   ├── config.ts                 # validated environment config
│   ├── logger.ts                 # pino setup
│   ├── orchestrator.ts           # closed loop + CLI
│   └── policy.ts                 # deterministic guardrails
├── test/
│   ├── cascade.test.ts
│   ├── client.test.ts
│   ├── config.test.ts
│   ├── contracts.test.ts
│   ├── finetune.test.ts
│   ├── helpers.ts
│   ├── mock-engine.test.ts
│   ├── orchestrator.test.ts
│   ├── policy.test.ts
│   └── world-model.test.ts
├── scripts/
│   └── demo-once.mjs             # cross-platform one-tick demo
├── finetune/
│   ├── train_lora.py             # PEFT LoRA trainer + merge + calibration
│   ├── requirements.txt
│   └── README.md
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
├── .dockerignore
├── LICENSE
├── package.json
├── package-lock.json
├── tsconfig.json
├── tsconfig.test.json
├── vitest.config.ts
└── README.md
```

### Responsibilities

- **`src/world-model/`** owns the domain contract. `schema.ts` defines the strict
  Zod state, `store.ts` persists revisions and transitions, and `simulator.ts`
  produces deterministic telemetry drift. `actions.ts` defines posture pruning.
- **`src/decision-engine/`** owns the model boundary. `contracts.ts` normalizes
  the TypeSafe/Jev wire shape, `client.ts` validates and retries, `cascade.ts`
  builds the three levels, and `server.ts` exposes `POST /v1/systemone`.
- **`src/actions/`** maps typed actions to world effects. The demo uses a
  simulator; production can replace it with Kubernetes, deploys, and PagerDuty.
- **`src/policy.ts`** converts model probabilities into an executable action, a
  fallback, or a review outcome using deterministic thresholds.
- **`src/orchestrator.ts`** runs the closed loop, persists every step, renders
  trajectories, handles failures, and exposes `--once` and `--reset`.
- **`src/ui/`** renders coarse answers, fine answers, uncertainty reduction,
  policy outcome, and the resulting world-state effect.
- **`src/finetune/`** exports labelled JSONL from decision history (with
  synthetic teacher data), splits by state, and evaluates a served adapter
  against the mock baseline. `finetune/train_lora.py` trains and merges the LoRA
  checkpoint; `finetune/README.md` covers hardware, serving, and troubleshooting.

---

## The Cascade Explained

Cascade borrows the useful part of NCM's coarse-to-fine idea without claiming to
reproduce NCM's latent search or training procedure. Each level answers a small
set of typed questions over the same validated world state.

| Level | Question ID | Type | Purpose |
| --- | --- | --- | --- |
| L1 Sketch | `situation` | `choice` | Classify the operating situation: `steady`, `degrading`, `outage`, or `recovering`. |
| L1 Sketch | `posture` | `choice` | Choose a response posture: `monitor`, `mitigate`, or `escalate`. |
| L1 Sketch | `customer_risk` | `noul` | Probability of current or imminent customer-visible impact. |
| L2 Refine | `severity_level` | `score` | Ordered severity: Low → Medium → High → Critical. |
| L2 Refine | `needs_human` | `noul` | Probability that a human incident commander should take over. |
| L3 Act | `next_action` | `choice` | Select one action from the pruned action space. |
| L3 Act | `safe_to_auto_remediate` | `noul` | Probability that automated remediation is safe right now. |

### How pruning works

L2 carries the L1 posture and refined severity forward, which fixes the pruned
action space offered to L3. The posture is not just a label:

| Coarse posture | L3 action space |
| --- | --- |
| `monitor` | `observe`, `monitor`, `close_incident`, `communicate` |
| `mitigate` | `scale_out`, `restart_service`, `rollback_deploy`, `freeze_deploys` |
| `escalate` | `page_oncall`, `rollback_deploy`, `freeze_deploys`, `communicate` |

If the normalized severity score is above `0.85`, `page_oncall` is added even
when the posture was `mitigate`. The fine model can still only choose from the
resulting typed `criteria` map.

### Why three levels?

Each level stays small and atomic for validation, calibration, and testing. The
coarse posture is auditable, the action space is pruned before the fine model
sees it, and probabilities are gated independently. The cascade stores
`postureEntropy`, `actionEntropy`, and `uncertaintyReduction` for every tick;
positive `uncertaintyReduction` means the fine action distribution was more
decisive than the coarse posture distribution.

---

## Policy Layer

The model proposes. `src/policy.ts` decides what may execute.

- **Confidence floors.** High-risk actions must meet `MIN_ACTION_CONFIDENCE`
  (default `0.4`). Low-risk actions use 70% of that floor (`0.28`) so a healthy
  system is not drowned in review items. Low confidence falls back to `observe`.
- **Safety gates.** `rollback_deploy` and `restart_service` require the
  `safe_to_auto_remediate` probability to meet `MIN_SAFETY_PROBABILITY`
  (default `0.6`). Below it, the action is blocked, `monitor` runs, and a review
  is queued.
- **Cooldowns.** Repeated actions are spaced by `ACTION_COOLDOWN_TICKS`
  (default `2`); high-risk actions use `HIGH_RISK_COOLDOWN_TICKS` (default `4`).
  `observe` is exempt from cooling down against itself.
- **Human review deduplication.** The orchestrator adds at most one review item
  per `ACTION_COOLDOWN_TICKS`, preventing a persistent incident from flooding
  the queue. A `page_oncall` counts as the human touch and adds no duplicate.
- **Severity reconciliation.** The fractional, probability-weighted L2 `score`
  maps back to the world-state severity enum:

| Normalized score | Severity |
| --- | --- |
| `≥ 0.70` | `critical` |
| `≥ 0.50` | `high` |
| `≥ 0.25` | `medium` |
| `< 0.25` | `low` |

**Hysteresis.** Upgrades are immediate. Downgrades require a normalized score
below `0.35`, preventing oscillation around a severity boundary.

### Deterministic interface

```ts
import { decidePolicy } from "./src/policy.js";

const outcome = decidePolicy({
  state,
  summary: cascade.summary,
  guardrails,
  currentTick: tick,
  lastExecutedTick: (action) => store.lastExecutedActionTick(action),
});

if (outcome.mode === "execute") {
  applyAction(outcome.action, state, { now });
}
```

The real loop also persists the transition, action record, world effect, and full
decision trajectory. `PolicyOutcome` exposes `mode`, `action`, `proposedAction`,
`reason`, `requiresReview`, `queueHumanReview`, `humanEscalation`,
`blockedHighRisk`, `lowConfidence`, `safetyBlocked`, and `cooldownBlocked`.

---

## Testing & Verification

The suite contains **63 tests across 9 files**: the original 55 plus 8 focused
fine-tuning tests. The original suite still includes a real HTTP round trip
through the mock engine and a SQLite-backed `executeTick()` integration test.

| Check | Result |
| --- | --- |
| `npm run typecheck` | ✅ Passed |
| `npm test` | ✅ Passed — 9 files, 63 tests |
| `npm run build` | ✅ Passed |
| `npm run demo:once` | ✅ Passed, exits `0` |
| `npm run start:demo` | ✅ Passed, 18-tick run, exits `0` |
| Unreachable-engine `--once` | ✅ Correctly exits `1` |
| Compiled `dist/` smoke test | ✅ Passed on an alternate port |
| Production dependency install | ✅ `npm ci --omit=dev` and `better-sqlite3` verified |
| `npm run finetune:export` | ✅ 1,854 records, grouped 80/20 split |
| `npm run finetune:evaluate:mock` | ✅ Markdown table emitted |
| Python trainer `--dry-run` | ✅ 1,482 train / 372 val records validated |
| Python LoRA training | 🟡 Not run here: local Python 3.14 lacks Laya's ML stack |

### Run the checks

```bash
npm run typecheck
npm test
npm run build
npm run demo:once
```

`npm run demo:once` is the fastest end-to-end smoke test: it starts the mock
engine, waits for health, runs exactly one tick, and shuts both processes down.
`npm run start:demo` exercises the scheduler, reset flow, 18 ticks, and graceful
shutdown.

The test suite covers strict world-state validation and store transitions, the
TypeSafe envelope normalizer, client retry behavior, mock-engine validation,
coarse-to-fine pruning, policy guardrails, severity reconciliation, and the full
HTTP + SQLite round trip.

---

## Docker

Docker and Compose are authored and YAML-validated, but **not built** on the
authoring machine because Docker was not installed. Treat the image as ready for
validation on your target platform, not as a verified build.

```bash
docker compose build
docker compose up --build
docker compose down -v
```

The compose file runs two services from one image: `engine`, the mock
Laya/TypeSafe server on container port `8080`, published only on
`127.0.0.1:8080` by default; and `orchestrator`, pointed at
`http://engine:8080`, with SQLite in the named volume `cascade-data`.

The orchestrator waits for the engine health check before starting. It does
**not** reset on startup, so use `docker compose down -v` for a fresh demo.
`DEMO_TICKS=18` is the default; set `DEMO_TICKS=0` for a long-running service.

The image is multi-stage: build dependencies and TypeScript compilation,
production-only dependencies, then a non-root runtime with `tini` as PID 1. The
build stages install `python3`, `make`, and `g++` so the native `better-sqlite3`
module can compile if no prebuilt binary is available.

---

## Replacing the Mock with Real Laya

The mock exists so the demo is deterministic, fast, and offline. Real Laya's
official server already speaks the same `POST /v1/systemone` contract, so the
application code does not change. There are two ways to use it:

- point the orchestrator's `DECISION_ENGINE_URL` directly at `laya-serve`, or
- fine-tune an adapter, set `LAYA_ADAPTER_PATH`, and let the engine proxy to it
  (see [Fine-Tuning Your Own Adapter](#fine-tuning-your-own-adapter)).

### 1. Install and run `laya-serve`

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install "laya[serve]"
LAYA_PRELOAD=1 LAYA_PORT=8000 laya-serve
```

The first run downloads the checkpoint; expect a sizeable download and possible
GPU requirements. Then update `.env` (Cascade's engine URL is
`DECISION_ENGINE_URL`):

```dotenv
DECISION_ENGINE_URL=http://127.0.0.1:8000
DECISION_MODEL=convaiinnovations/laya
```

### 2. Restart the orchestrator

```bash
npm run start:orchestrator -- --reset
```

No TypeScript changes are required. The client accepts Laya's Jev-compatible
envelope and normalizes it into the same typed answers used by the mock.

If you want the strictest wire shape, set `LAYA_JEV_STRICT=1` on the Laya server.
Laya exposes its own health endpoint at `/health`; Cascade only depends on
`POST /v1/systemone`.

### 3. Calibration caveat

Laya's probabilities are signals, not guarantees. Before production use, measure
calibration and accuracy on labelled incident decisions, tune
`HUMAN_REVIEW_THRESHOLD`, `MIN_ACTION_CONFIDENCE`, and
`MIN_SAFETY_PROBABILITY` on your workload, and keep the deterministic policy
authoritative.

---

## Fine-Tuning Your Own Adapter

The stock checkpoint is a general decision model; it has not seen your incident
vocabulary, your action space, or your policy's notion of a good action. Cascade
ships a complete pipeline that turns recorded decision runs into Laya training
data, trains a LoRA adapter, merges it into a standard checkpoint, and measures
whether it actually drives the policy better than the mock.

The full guide, including hardware notes for 6 GB GPUs and Apple Silicon, is in
[`finetune/README.md`](finetune/README.md). The five steps are:

### 1. Export typed training data

```bash
npm run finetune:export
```

This writes `finetune-data/cascade-train.jsonl` and `cascade-val.jsonl` (an 80/20
split grouped by state) plus `manifest.json`. One line is one decision level with
`state`, typed `questions`, and Laya-native `expected` / `gold` labels. When
history is thin, the exporter adds at least 500 synthetic states labelled by the
mock engine's deterministic rules.

### 2. Train a LoRA adapter

```bash
pip install -r finetune/requirements.txt
python finetune/train_lora.py --dry-run
python finetune/train_lora.py
```

The trainer adapts `Wqkv`, `Wo`, and `Wi` with rank `16`, alpha `32`, and
dropout `0.05`; uses AdamW at `1e-4` with weight decay `0.01`, micro-batch `8`,
gradient accumulation `8`, and up to 4 epochs with validation-accuracy early
stopping; fits temperature scaling on a held-out calibration slice; calls
`merge_and_unload()`; and writes `./finetune-output/cascade-laya/` in Laya's
standard checkpoint layout.

### 3. Serve the merged checkpoint

```bash
LAYA_EXTRA_MODELS='{"cascade":"./finetune-output/cascade-laya"}' \
LAYA_MODELS=cascade LAYA_DEFAULT_MODEL=cascade LAYA_PORT=8000 laya-serve
```

`laya-serve` exposes `/v1/systemone` and `/health`. Cascade's client also supports
an OpenAI-compatible `/v1/chat/completions` wrapper when one is available.

### 4. Point Cascade at the adapter

```dotenv
LAYA_ADAPTER_PATH=./finetune-output/cascade-laya
LAYA_BASE_URL=http://127.0.0.1:8000
LAYA_PROTOCOL=auto
LAYA_FALLBACK_TO_MOCK=true
```

Restart the engine. If the adapter directory exists, `/v1/systemone` is proxied
to Laya and `/healthz` reports `"provider": "laya"`. If it does not, the mock is
used unchanged. If Laya is unreachable and `LAYA_FALLBACK_TO_MOCK=true`, the
engine logs the failure and answers with the mock. Set
`LAYA_ADAPTER_REQUIRED=true` to make a missing adapter a startup error.

### 5. Evaluate mock vs adapter

```bash
npm run finetune:evaluate          # with laya-serve running
npm run finetune:evaluate:mock     # baseline table without an adapter
```

The evaluator replays the validation split through both engines and reports
choice accuracy, score MAE, noul ECE, and policy-action consistency, then writes
`finetune-output/evaluation.md`. Policy-action consistency is the decisive
metric: a model can improve per-question accuracy and still cause Cascade to
execute a different action.

#### Benchmark table

Upstream Laya's published typed-decision benchmark is context, not a Cascade
result. Replace the placeholders with your own evaluation output.

| Benchmark | Base Laya | Fine-tuned adapter | Jev (published) |
| --- | ---: | ---: | ---: |
| Upstream typed decisions (2,000 decisions) | 0.362 | 0.766 | 0.727 |
| Cascade validation choice accuracy | _measure_ | _measure_ | n/a |
| Cascade policy-action accuracy | _measure_ | _measure_ | n/a |
| Cascade noul ECE (lower is better) | _measure_ | _measure_ | n/a |

---

## Environment Variables

Copy `.env.example` to `.env` and adjust as needed. Blank optional secrets are
treated as unset.

| Variable | Default | Description |
| --- | --- | --- |
| `NODE_ENV` | `development` | Runtime mode: `development`, `test`, or `production`. |
| `ENGINE_HOST` | `127.0.0.1` | Host the mock engine binds to. |
| `ENGINE_PORT` | `8080` | Port the mock engine listens on. |
| `ENGINE_HOST_PORT` | `8080` | Docker Compose only: published host port for the engine. |
| `DECISION_ENGINE_API_KEY` | unset | Optional bearer token. When set, the engine requires it and the client sends it. |
| `DECISION_ENGINE_URL` | `http://127.0.0.1:8080` | Base URL of the TypeSafe/Jev-compatible engine. |
| `DECISION_MODEL` | `convaiinnovations/laya` | Model ID sent with each decision request. |
| `REQUEST_TIMEOUT_MS` | `15000` | Per-request timeout in milliseconds. |
| `ENGINE_MAX_RETRIES` | `2` | Retries for connection failures and retryable HTTP statuses. |
| `LAYA_ADAPTER_PATH` | `./finetune-output/cascade-laya` | Adapter directory. When it exists, the engine proxies to `laya-serve`; otherwise it uses the mock. |
| `LAYA_BASE_URL` | `http://127.0.0.1:8000` | Base URL of the local `laya-serve` deployment. |
| `LAYA_PROTOCOL` | `auto` | `auto`, `openai` (`/v1/chat/completions`), or `native` (`/v1/systemone`). |
| `LAYA_API_KEY` | unset | Optional bearer token sent to `laya-serve`. |
| `LAYA_TIMEOUT_MS` | `60000` | Per-request adapter timeout. Local inference can be slow on CPU/MPS. |
| `LAYA_FALLBACK_TO_MOCK` | `true` | Answer with the mock if the adapter is unreachable. |
| `LAYA_ADAPTER_REQUIRED` | `false` | Refuse startup when `LAYA_ADAPTER_PATH` is missing. |
| `FINETUNE_DATA_DIR` | `./finetune-data` | Default export/evaluation data directory. |
| `FINETUNE_OUTPUT_DIR` | `./finetune-output` | Default merged checkpoint and evaluation output directory. |
| `DATABASE_PATH` | `./data/cascade.db` | SQLite path. Use `:memory:` for an ephemeral world. |
| `TICK_INTERVAL_MS` | `3000` | Delay between orchestrator ticks. Minimum `250`. |
| `DEMO_TICKS` | `18` | Number of ticks before exit. `0` means run until interrupted. |
| `SEED` | `42` | Seed for deterministic simulator behavior. |
| `HUMAN_REVIEW_THRESHOLD` | `0.8` | `needs_human` value above which a review is queued. |
| `MIN_ACTION_CONFIDENCE` | `0.4` | Confidence floor for high-risk actions. |
| `MIN_SAFETY_PROBABILITY` | `0.6` | Safety floor for high-risk actions. |
| `CRITICAL_SEVERITY_SCORE` | `0.7` | Normalized score at or above which severity becomes `critical`. |
| `ACTION_COOLDOWN_TICKS` | `2` | Minimum gap between repeated actions and review items. |
| `HIGH_RISK_COOLDOWN_TICKS` | `4` | Longer cooldown for rollback and restart. |
| `LOG_LEVEL` | `info` | `fatal`, `error`, `warn`, `info`, `debug`, `trace`, or `silent`. |
| `LOG_PRETTY` | `true` | Human-readable terminal logs. Set `false` for JSON logs. |

---

## Roadmap

- [ ] Integrate real Laya weights and validate calibration on incident data.
- [x] Add a fine-tuning pipeline with LoRA training, temperature scaling, and adapter evaluation.
- [ ] Add Docker build and Compose smoke tests to CI.
- [ ] Add configurable additional cascade levels or domain-specific question packs.
- [ ] Build a web UI for browsing persisted decision trajectories.
- [ ] Add a benchmark suite for latency, cost, and decision quality.
- [ ] Add a plugin system for custom deterministic policy rules.

---

## Contributing & License

### Contributing

1. Fork the repository and create a focused branch.
2. Make the change with tests.
3. Run `npm run typecheck`, `npm test`, and `npm run build`.
4. Open a pull request describing the behavior change and the verification run.

Please keep the policy layer deterministic and model-independent. If you change
the question contract, update the cascade tests, trajectory renderer, and README
together.

### License

MIT. See [LICENSE](./LICENSE).

The mock engine, schemas, and orchestration code are original to this project.
Laya weights and the `laya` package are Apache-2.0 from Convai Innovations.
TypeSafe and Jev are separate services with their own terms.

---

## Acknowledgments

- [Jev AI typesafe-ai](https://github.com/jev-ai/typesafe-ai) for the typed-decision philosophy and the `POST /v1/systemone` model.
- [TypeSafe documentation](https://docs.typesafe.ai/) and [Jev API documentation](https://thejevai.com/docs) for the contract and question types.
- [Laya](https://huggingface.co/convaiinnovations/laya) from Convai Innovations for open weights and local serving.
- [HazyResearch NCM](https://github.com/HazyResearch/ncm) for coarse-to-fine inspiration; Cascade is not a reproduction of its latent search.
- The TypeScript, Zod, Express, better-sqlite3, Pino, and Vitest maintainers for the foundations.

---

Built with inspiration from Jev AI's [typesafe-ai](https://github.com/jev-ai/typesafe-ai).
