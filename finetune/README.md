# Fine-tuning a Cascade adapter

Cascade's decision layer is model-agnostic: the orchestrator sends typed
questions over the TypeSafe/Jev contract and the deterministic policy layer
decides what may execute. This directory trains a **Laya** adapter that answers
Cascade's seven questions better than the zero-shot base checkpoint, then serves
it behind the same contract.

The pipeline has three commands:

```bash
npm run finetune:export       # SQLite history + synthetic teacher data -> JSONL
npm run finetune:train        # LoRA fine-tune -> merged Laya checkpoint
npm run finetune:evaluate     # mock vs adapter on the validation split
```

---

## 1. Export training data

```bash
npm run finetune:export
```

By default this reads `./data/cascade.db`, keeps the recorded decision runs, and
adds synthetic teacher labels when history is thin. It writes:

```text
finetune-data/
├── cascade-train.jsonl   # 80% of state groups
├── cascade-val.jsonl     # 20% of state groups
└── manifest.json         # counts, seed, sources, split sizes
```

One JSONL line is one **decision level** (`sketch`, `refine`, or `act`), not a
whole incident:

```json
{
  "id": "SYN-0001:synthetic:sketch",
  "source": "synthetic",
  "level": "sketch",
  "state": { "incidentId": "SYN-0001", "systemStatus": "degraded", "...": "..." },
  "questions": {
    "situation": { "type": "choice", "instructions": "...", "criteria": { "...": "..." } }
  },
  "expected": { "situation": "degrading" },
  "gold": {
    "situation": { "probabilities": { "steady": 0.02, "degrading": 0.91, "...": 0.07 } }
  },
  "metadata": { "teacher": "mock", "groupId": "SYN-0001@2026-01-01T00:00:00.000Z" }
}
```

Labels follow Laya's native shapes:

| Question type | `expected` | `gold.probabilities` keys |
| --- | --- | --- |
| `choice` | criterion key | criterion keys |
| `score` | fractional level, e.g. `1.5` | level indexes as strings, `"0"`…`"n-1"` |
| `noul` | boolean | `"false"`, `"true"` |

Useful flags:

```bash
npm run finetune:export -- --synthetic 1200      # force more teacher states
npm run finetune:export -- --no-synthetic        # history only
npm run finetune:export -- --db ./data/other.db --out ./finetune-data
npm run finetune:export -- --seed 7 --val-fraction 0.15
```

History labels use the recorded model answers. At the `act` level, when the
recorded policy executed a valid criterion, the action distribution is aligned to
that policy action, because that is the decision the system actually acted on.
Policy fallbacks outside the offered action space (for example `observe` after a
`mitigate` posture) are skipped rather than taught as invalid labels.

The split is **grouped by state**: all three levels of a state land on the same
side. Shuffling records independently would leak the state and its coarse answers
into validation.

---

## 2. Train the LoRA adapter

### Dependencies

Laya needs a supported Python (3.10–3.12) and PyTorch. This repository was
authored on Python 3.14, where Laya's ML stack is not installable, so training was
not executed here. The TypeScript export, client, server wiring, and evaluator
are verified; the trainer is documented and dry-run validated.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r finetune/requirements.txt
```

If PyTorch needs a platform-specific wheel (CUDA, XPU, CPU-only), install it
first from the index in the [PyTorch guide](https://pytorch.org/get-started/locally/),
then install the rest.

### Validate the data without training

```bash
python finetune/train_lora.py --dry-run
```

This reads both JSONL files and prints record, state, level, and label counts. It
does not import Torch or Laya.

### Train

```bash
python finetune/train_lora.py \
  --train finetune-data/cascade-train.jsonl \
  --val finetune-data/cascade-val.jsonl \
  --output finetune-output/cascade-laya
```

Defaults match the published Laya recipe where it matters and the Cascade
requirements exactly:

| Setting | Value |
| --- | --- |
| LoRA target modules | `Wqkv`, `Wo`, `Wi` (ModernBERT attention projections) |
| LoRA rank / alpha / dropout | `16` / `32` / `0.05` |
| Optimizer | AdamW |
| Learning rate | `1e-4` |
| Weight decay | `0.01` |
| Micro-batch × gradient accumulation | `8 × 8` (effective batch 64) |
| Epochs | `4`, with validation-accuracy early stopping (`--patience 1`) |
| Loss | soft cross-entropy against `gold`/`expected` |
| Calibration | temperature scaling on a held-out 10% split (max 400 items) |

The head (`head`, `type_emb`, `scorer`, `act_head`) is trained through PEFT's
`modules_to_save`, so the typed decision head can adapt while the encoder stays
mostly frozen. `--target-modules`, `--rank`, `--alpha`, `--dropout`, `--lr`, and
the batch knobs are all overridable.

### What gets written

```text
finetune-output/cascade-laya/
├── model.safetensors          # merged weights (fp16)
├── encoder/                   # ModernBERT config + weights
├── tokenizer/                 # tokenizer files
├── rl_agent_config.json       # Laya config, max lengths, fitted temperatures
├── lora-adapter/              # unmerged PEFT adapter (for inspection/resume)
└── training_summary.json      # loss history, best epoch, LoRA/optimizer settings
```

The trainer calls `merge_and_unload()` before `save_checkpoint`, so
`laya.load()` and `laya-serve` read a standard checkpoint with no PEFT dependency
at inference time. Temperature scaling is fitted **after** training on a
calibration slice that was held out before the first optimizer step, and the
per-type temperatures are stored in `rl_agent_config.json`.

---

## 3. Serve the adapter

`laya-serve` registers checkpoints by name. Point it at the merged directory with
`LAYA_EXTRA_MODELS`, then preload that name:

```bash
pip install "laya[serve]"

LAYA_EXTRA_MODELS='{"cascade":"./finetune-output/cascade-laya"}' \
LAYA_MODELS=cascade \
LAYA_DEFAULT_MODEL=cascade \
LAYA_PORT=8000 \
laya-serve
```

PowerShell:

```powershell
$env:LAYA_EXTRA_MODELS='{"cascade":"./finetune-output/cascade-laya"}'
$env:LAYA_MODELS="cascade"
$env:LAYA_DEFAULT_MODEL="cascade"
$env:LAYA_PORT="8000"
laya-serve
```

The server exposes the native `POST /v1/systemone` endpoint (and `/health`).
Cascade's adapter client defaults to `LAYA_PROTOCOL=auto`: it tries an
OpenAI-compatible `/v1/chat/completions` first and falls back to the native
endpoint when the server does not implement the OpenAI path. With plain
`laya-serve`, the native path is used.

---

## 4. Point Cascade at it

Add to `.env`:

```dotenv
LAYA_ADAPTER_PATH=./finetune-output/cascade-laya
LAYA_BASE_URL=http://127.0.0.1:8000
LAYA_PROTOCOL=auto
LAYA_FALLBACK_TO_MOCK=true
```

Restart the engine:

```bash
npm run start:engine
```

At startup the engine checks `LAYA_ADAPTER_PATH`. If the directory exists, it
proxies `/v1/systemone` to the local Laya server and reports
`"provider": "laya"` from `/healthz`. If the directory does not exist, it uses the
deterministic mock exactly as before. If the adapter exists but the server is
unreachable and `LAYA_FALLBACK_TO_MOCK=true`, it logs the failure and answers
with the mock rather than failing the tick. Set `LAYA_ADAPTER_REQUIRED=true` to
refuse startup when the adapter directory is missing.

No policy or cascade code changes: the client normalizes both wire formats into
the same `DecisionResult` and the same `choice` / `score` / `noul` answer types.

---

## 5. Evaluate

With `laya-serve` running:

```bash
npm run finetune:evaluate
```

Without a served adapter, emit the mock baseline and a placeholder table:

```bash
npm run finetune:evaluate:mock
```

The evaluator replays the validation JSONL level by level through both engines,
then reconstructs each cascade summary and runs the real deterministic policy. It
writes `finetune-output/evaluation.md` and prints the same table:

| Metric | Mock | Laya (fine-tuned) | Δ (Laya − Mock) |
| --- | ---: | ---: | ---: |
| Choice accuracy (↑) | — | — | — |
| Score MAE (↓) | — | — | — |
| noul ECE (↓) | — | — | — |
| Policy-action accuracy vs labels (↑) | — | — | — |
| Policy-action agreement with mock (↑) | 1.000 | — | — |

- **Choice accuracy** is top-1 agreement with the stored criterion label.
- **Score MAE** is mean absolute error on the ordered severity level.
- **noul ECE** is 10-bin expected calibration error for the yes-probability.
- **Policy-action accuracy** compares each engine's executable policy action to
  the policy action implied by the stored labels.
- **Policy-action agreement** is the fraction of validation states where both
  engines drive the policy to the same action. This is the metric that matters
  for Cascade: a model can be more accurate per question and still cause a
  different action.

Flags: `--data`, `--adapter`, `--base-url`, `--protocol`, `--limit`, `--out`,
`--mock-only`, `--require-laya`.

---

## Hardware and runtime

### 6 GB VRAM

The defaults fit comfortably in 6 GB. The 421M-parameter checkpoint uses roughly
2.5–3 GB at micro-batch 8 with fp16 autocast; the published LoRA run reports
about 2.6 GB peak training VRAM. If you are close to the limit:

```bash
python finetune/train_lora.py --micro-batch 4 --grad-accum 16
```

The effective batch stays 64. Closing other GPU applications and lowering
`--max-len` (for example to `384`) are the next knobs. `--no-amp` doubles
activation memory and is only useful for debugging numerics.

### Apple Silicon (MPS)

```bash
python finetune/train_lora.py --device mps
```

Autocast is disabled on MPS; training runs in fp32 and is slower than CUDA. If an
operator is missing on your PyTorch build, set
`PYTORCH_ENABLE_MPS_FALLBACK=1`. Use a recent `transformers` (ModernBERT support
landed in 4.48) and expect the first epoch to include compilation/warm-up time.

### RTX 3050 reference

An 18.6k-record run takes about **7 hours** on an RTX 3050 at the defaults. The
export produced by this repository is typically ~1.8k records (600 synthetic
states × 3 levels), so a full run is usually under an hour. Throughput scales
roughly linearly with record count; validation and calibration add a small fixed
cost.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `No module named laya` | `pip install -r finetune/requirements.txt` in the active venv. |
| `Unsupported Python version` | Use Python 3.10–3.12 for Laya's ML stack. |
| CUDA out of memory | `--micro-batch 4 --grad-accum 16`, close other GPU apps, or lower `--max-len`. |
| `laya-serve` cannot find `cascade` | Set `LAYA_EXTRA_MODELS` before `LAYA_MODELS`, and restart the server. |
| Engine still reports `mock-laya` | `LAYA_ADAPTER_PATH` is relative to the engine's working directory; use an absolute path or run from the repo root. |
| Adapter loads but decisions are nonsense | Confirm `rl_agent_config.json` came from the merged checkpoint and that `LAYA_DEFAULT_MODEL=cascade`. |
| Evaluation is slow | Use `--limit 50` while iterating; the default runs every validation state. |
| `response_format` errors | Leave `LAYA_PROTOCOL=auto`; the client falls back to `/v1/systemone`. |

---

## Benchmark reference

Upstream Laya's typed-decision benchmark is not a Cascade benchmark. Treat these
numbers as context for what fine-tuning can buy, and replace the placeholders
with your own evaluation output.

| Benchmark | Base Laya | Fine-tuned Laya | Jev (published) |
| --- | ---: | ---: | ---: |
| Upstream typed decisions (2,000 decisions) | 0.362 | 0.766 | 0.727 |
| Cascade validation choice accuracy | _run `finetune:evaluate`_ | _run `finetune:evaluate`_ | n/a |
| Cascade policy-action accuracy | _run `finetune:evaluate`_ | _run `finetune:evaluate`_ | n/a |
| Cascade noul ECE (lower is better) | _run `finetune:evaluate`_ | _run `finetune:evaluate`_ | n/a |

The upstream base checkpoint scores near chance zero-shot; fine-tuning is where
most of the value is. Cascade's synthetic teacher data is generated from the mock
engine's deterministic rules, so it teaches the adapter to imitate a reasonable
incident policy, not to discover a new one. Replace synthetic data with recorded
human-reviewed decisions as they accumulate.

---

## Data and privacy

`finetune-data/` and `finetune-output/` are git-ignored. Exported states are
incident metadata (service names, error rates, alert counts), not customer
payloads. Review the database before exporting if your deployment stores
sensitive fields elsewhere.
