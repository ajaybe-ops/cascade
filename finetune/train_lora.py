#!/usr/bin/env python3
"""LoRA fine-tuning for Cascade's Laya adapter.

This is the PEFT alternative to Laya's native RLCD trainer. It keeps Laya's
checkpoint layout, tokenizer, typed-question encoding and calibration code, and
replaces the full-encoder update with a LoRA adapter on the ModernBERT attention
projections (`Wqkv`, `Wo`, `Wi`). The trained adapter is merged back into the
base weights with `merge_and_unload()`, so the result is a standard Laya
checkpoint that `laya.load()` and `laya-serve` can read.

Data is the JSONL produced by `npm run finetune:export`:

    {"state": {...}, "questions": {...}, "expected": {...}, "gold": {...}, ...}

One line is one decision level. Extra Cascade fields (`id`, `source`, `level`,
`metadata`) are ignored by Laya's reader.

Hardware notes
--------------
* 6 GB VRAM: the defaults (micro-batch 8, gradient accumulation 8, 4 epochs,
  fp16 autocast on CUDA) fit a 421M-parameter Laya checkpoint in roughly 2.5-3
  GB. If you OOM, lower `--micro-batch` to 4 and raise `--grad-accum` to 16;
  the effective batch stays 64.
* Apple Silicon: pass `--device mps`. Autocast is disabled on MPS because fp16
  autocast is not reliable there; training runs in fp32 and is slower.
* RTX 3050 (8 GB): 18.6k records is about 7 hours at the defaults. Our export
  is ~1.8k records, so a run is typically under an hour.

Requirements
------------
    pip install -r finetune/requirements.txt

The `laya` package provides `load_checkpoint`, `items_from_rows`, `encode_item`,
`collate_items`, `soft_ce_loss`, `calibration_records` and `fit_temperature_map`.
Pin the same Laya revision you serve; the checkpoint format is versioned.

Usage
-----
    python finetune/train_lora.py \
      --train finetune-data/cascade-train.jsonl \
      --val finetune-data/cascade-val.jsonl \
      --output finetune-output/cascade-laya

Then serve it:

    laya-serve --model finetune-output/cascade-laya --port 8000

and point Cascade at it with `LAYA_ADAPTER_PATH=./finetune-output/cascade-laya`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

DEFAULT_TARGET_MODULES = ("Wqkv", "Wo", "Wi")
DEFAULT_RANK = 16
DEFAULT_ALPHA = 32
DEFAULT_DROPOUT = 0.05
DEFAULT_LR = 1e-4
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_MICRO_BATCH = 8
DEFAULT_GRAD_ACCUM = 8
DEFAULT_EPOCHS = 4
DEFAULT_CALIB_MAX = 400
DEFAULT_CALIB_FRAC = 0.1
DEFAULT_SEED = 42


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune a Laya checkpoint on Cascade decision JSONL.",
    )
    parser.add_argument("--train", default="finetune-data/cascade-train.jsonl")
    parser.add_argument("--val", default="finetune-data/cascade-val.jsonl")
    parser.add_argument("--output", default="finetune-output/cascade-laya")
    parser.add_argument(
        "--base-model",
        default="convaiinnovations/laya",
        help="Local Laya checkpoint directory or Hub ID.",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, xpu or cpu")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--micro-batch", type=int, default=DEFAULT_MICRO_BATCH)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--rank", type=int, default=DEFAULT_RANK)
    parser.add_argument("--alpha", type=int, default=DEFAULT_ALPHA)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument(
        "--target-modules",
        nargs="+",
        default=list(DEFAULT_TARGET_MODULES),
        help="Module name suffixes to adapt (default: Wqkv Wo Wi).",
    )
    parser.add_argument("--calib-max", type=int, default=DEFAULT_CALIB_MAX)
    parser.add_argument("--calib-frac", type=float, default=DEFAULT_CALIB_FRAC)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--head-max-len", type=int, default=None)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA fp16 autocast.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the JSONL and print a plan without importing torch or Laya.",
    )
    return parser.parse_args(argv)


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(row, dict):
                raise SystemExit(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def dry_run(args: argparse.Namespace) -> int:
    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.val) if Path(args.val).exists() else []

    def describe(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
        levels: Counter[str] = Counter()
        questions = 0
        labelled = 0
        states: set[str] = set()
        for row in rows:
            levels[str(row.get("level", "unknown"))] += 1
            questions += len(row.get("questions") or {})
            expected = row.get("expected") or {}
            gold = row.get("gold") or {}
            labelled += len(set(expected) | set(gold))
            state = row.get("state")
            if isinstance(state, dict):
                states.add(
                    f"{state.get('incidentId', '?')}@{state.get('updatedAt', '?')}"
                )
        return {
            "records": len(rows) if isinstance(rows, list) else "n/a",
            "states": len(states),
            "levels": dict(levels),
            "questions": questions,
            "labelled": labelled,
        }

    plan = {
        "train": describe(train_rows),
        "validation": describe(val_rows),
        "lora": {
            "rank": args.rank,
            "alpha": args.alpha,
            "dropout": args.dropout,
            "target_modules": args.target_modules,
        },
        "optimizer": {
            "name": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "micro_batch": args.micro_batch,
            "grad_accum": args.grad_accum,
            "effective_batch": args.micro_batch * args.grad_accum,
            "epochs": args.epochs,
        },
        "output": str(Path(args.output).resolve()),
    }
    print(json.dumps(plan, indent=2))
    return 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def snapshot_trainable(model: Any) -> dict[str, Any]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def restore_trainable(model: Any, snapshot: dict[str, Any]) -> None:
    import torch

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            saved = snapshot.get(name)
            if saved is not None:
                parameter.copy_(saved.to(parameter.device))


def forward_logits(model: Any, batch: dict[str, Any], device: Any) -> Any:
    kwargs: dict[str, Any] = {}
    if "option_ids" in batch:
        kwargs["position_ids"] = batch["position_ids"].to(device)
        kwargs["option_ids"] = batch["option_ids"].to(device)

    output = model(
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        batch["marker_pos"].to(device),
        batch["marker_mask"].to(device),
        batch["qtype"].to(device),
        **kwargs,
    )
    logits = output[0] if isinstance(output, tuple) else output
    return logits.float()


def evaluate_accuracy(
    model: Any,
    tokenizer: Any,
    items: Sequence[dict[str, Any]],
    device: Any,
    max_len: int,
    head_max_len: int,
    batch_size: int,
    parallel: bool,
) -> float:
    import torch
    from laya.common import collate_items
    from laya.train import encode_item

    if not items:
        return 0.0

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = [
                encode_item(tokenizer, item, max_len, head_max_len, parallel=parallel)
                for item in items[start : start + batch_size]
            ]
            batch = collate_items([chunk], tokenizer.pad_token_id)
            logits = forward_logits(model, batch, device)
            mask = batch["marker_mask"].to(device)
            target = batch["target"].to(device)
            predicted = logits.masked_fill(~mask, -1e4).argmax(dim=-1)
            gold = target.argmax(dim=-1)
            correct += int((predicted == gold).sum().item())
            total += len(chunk)
    return correct / total if total else 0.0


def train(args: argparse.Namespace) -> int:
    try:
        import torch
        from laya.calibrate import fit_temperature_map
        from laya.common import collate_items
        from laya.train import (
            calibration_records,
            encode_item,
            items_from_rows,
            load_checkpoint,
            read_data,
            resolve_device,
            save_checkpoint,
            soft_ce_loss,
            split_calibration,
        )
        from peft import LoraConfig, get_peft_model
    except ImportError as error:
        print(
            "Missing training dependency: %s\n"
            "Install them with: pip install -r finetune/requirements.txt\n"
            "Laya requires a supported Python (3.10-3.12); this interpreter is %s."
            % (error, sys.version.split()[0]),
            file=sys.stderr,
        )
        return 2

    set_seed(args.seed)
    device = resolve_device(args.device)

    model, tokenizer, cfg = load_checkpoint(args.base_model)
    model.to(device)
    max_len = args.max_len or int(cfg.get("max_len", 512))
    head_max_len = args.head_max_len or int(cfg.get("head_max_len", 192))
    parallel = cfg.get("option_layout") == "parallel"

    train_rows = read_data(args.train)
    train_items, skipped = items_from_rows(tokenizer, train_rows, max_len, head_max_len)
    if not train_items:
        print("No trainable items were produced from %s: %r" % (args.train, skipped), file=sys.stderr)
        return 2

    train_items, calibration_items = split_calibration(
        train_items, args.calib_max, args.calib_frac, args.seed
    )

    val_items: list[dict[str, Any]] = []
    if Path(args.val).exists():
        val_rows = read_data(args.val)
        val_items, val_skipped = items_from_rows(tokenizer, val_rows, max_len, head_max_len)
        if val_skipped:
            print("validation skipped: %r" % (val_skipped,), file=sys.stderr)

    modules_to_save = [
        name
        for name in ("head", "type_emb", "scorer", "act_head")
        if getattr(model, name, None) is not None
    ]
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        target_modules=list(args.target_modules),
        modules_to_save=modules_to_save or None,
    )
    model = get_peft_model(model, lora_config)
    model.to(device)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, weight_decay=args.weight_decay
    )

    steps_per_epoch = math.ceil(len(train_items) / args.micro_batch)
    updates_per_epoch = math.ceil(steps_per_epoch / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, updates_per_epoch * args.epochs),
        eta_min=args.lr * 0.01,
    )

    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda") if amp else None

    print(
        "device %s | train items %d | calibration items %d | validation items %d"
        % (device, len(train_items), len(calibration_items), len(val_items)),
        flush=True,
    )
    print(
        "effective batch %d (micro %d x accum %d), %d optimizer updates over %d epoch(s)"
        % (
            args.micro_batch * args.grad_accum,
            args.micro_batch,
            args.grad_accum,
            updates_per_epoch * args.epochs,
            args.epochs,
        ),
        flush=True,
    )

    history: list[float] = []
    best_accuracy = -1.0
    best_epoch = -1
    best_state: Optional[dict[str, Any]] = None
    stale_epochs = 0

    for epoch in range(args.epochs):
        model.train()
        order = list(range(len(train_items)))
        random.Random(args.seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        step = 0
        for start in range(0, len(order), args.micro_batch):
            chunk = [
                encode_item(
                    tokenizer,
                    train_items[index],
                    max_len,
                    head_max_len,
                    parallel=parallel,
                )
                for index in order[start : start + args.micro_batch]
            ]
            batch = collate_items([chunk], tokenizer.pad_token_id)

            autocast = (
                torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=True,
                )
                if amp
                else nullcontext()
            )
            with autocast:
                logits = forward_logits(model, batch, device)
                mask = batch["marker_mask"].to(device)
                target = batch["target"].to(device)
                loss = soft_ce_loss(logits, target, mask)

            window_start = (step // args.grad_accum) * args.grad_accum
            window_size = min(args.grad_accum, steps_per_epoch - window_start)
            scaled = loss / max(1, window_size)

            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            step += 1
            if step % args.grad_accum == 0 or start + args.micro_batch >= len(order):
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.item())

        mean_loss = total_loss / max(1, step)
        history.append(mean_loss)

        if val_items:
            accuracy = evaluate_accuracy(
                model,
                tokenizer,
                val_items,
                device,
                max_len,
                head_max_len,
                batch_size=16,
                parallel=parallel,
            )
            print(
                "epoch %d/%d loss %.4f val_accuracy %.4f"
                % (epoch + 1, args.epochs, mean_loss, accuracy),
                flush=True,
            )
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_epoch = epoch + 1
                best_state = snapshot_trainable(model)
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    print(
                        "early stopping after epoch %d (best %.4f at epoch %d)"
                        % (epoch + 1, best_accuracy, best_epoch),
                        flush=True,
                    )
                    break
        else:
            print(
                "epoch %d/%d loss %.4f (no validation set)"
                % (epoch + 1, args.epochs, mean_loss),
                flush=True,
            )

    if best_state is not None:
        restore_trainable(model, best_state)
        print("restored best epoch %d (val_accuracy %.4f)" % (best_epoch, best_accuracy), flush=True)

    model.eval()

    # Temperature scaling is fitted on held-out calibration items, never on the
    # validation split used for early stopping.
    if calibration_items:
        records = calibration_records(
            model,
            tokenizer,
            calibration_items,
            device,
            max_len,
            head_max_len,
            parallel=parallel,
        )
        fitted = fit_temperature_map(records)
    else:
        fitted = {
            "temperature": cfg.get("temperature", [1.0, 1.0, 1.0]),
            "temperature_by_options": cfg.get("temperature_by_options", {}),
        }

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep the unmerged adapter for inspection and for resuming with PEFT.
    model.save_pretrained(str(output_dir / "lora-adapter"))

    merged = model.merge_and_unload()
    final_cfg = dict(
        cfg,
        max_len=max_len,
        head_max_len=head_max_len,
        temperature=fitted["temperature"],
        temperature_by_options=fitted.get("temperature_by_options", {}),
    )
    save_checkpoint(merged, tokenizer, final_cfg, str(output_dir))

    summary = {
        "base_model": args.base_model,
        "device": str(device),
        "train_items": len(train_items),
        "calibration_items": len(calibration_items),
        "validation_items": len(val_items),
        "epochs_run": len(history),
        "loss_history": history,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_accuracy,
        "lora": {
            "rank": args.rank,
            "alpha": args.alpha,
            "dropout": args.dropout,
            "target_modules": list(args.target_modules),
            "modules_to_save": modules_to_save,
        },
        "optimizer": {
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "micro_batch": args.micro_batch,
            "grad_accum": args.grad_accum,
            "epochs": args.epochs,
        },
        "temperature": fitted["temperature"],
        "temperature_by_options": fitted.get("temperature_by_options", {}),
        "skipped": skipped,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8"
    )

    print(
        "saved merged checkpoint to %s (load with laya.load, serve with laya-serve)"
        % output_dir,
        flush=True,
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return dry_run(args)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
