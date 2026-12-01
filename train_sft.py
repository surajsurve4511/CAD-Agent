"""CPU-friendly LoRA fine-tuning for the CAD trace dataset.

This deliberately uses a small, explicit PyTorch loop instead of TRL's changing
SFTTrainer API. Install the packages from requirements-train.txt in the isolated
Conda environment, then run for example:

    python train_sft.py --out cad-agent-lora --max_steps 5   # smoke run
    python train_sft.py --out cad-agent-lora --epochs 2
    python train_sft.py --out cad-agent-lora --epochs 2 --resume

Checkpoints contain adapter weights, optimizer/scheduler state, and the data
position. Training is intentionally CPU-only by default; use --device cuda to
opt in to a CUDA device.
"""
import argparse
import json
import math
import os
import random
import shutil
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_row(row, tokenizer, max_len):
    prompt = tokenizer.apply_chat_template(
        row["prompt"], tokenize=False, add_generation_prompt=True
    )
    answer = row["completion"][0]["content"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is not None:
        answer_ids.append(tokenizer.eos_token_id)
    # Keep the full answer and trim only the left side of an unusually long prompt.
    if len(answer_ids) >= max_len:
        answer_ids = answer_ids[-(max_len - 1):] + ([tokenizer.eos_token_id] if tokenizer.eos_token_id else [])
    prompt_ids = prompt_ids[-max(0, max_len - len(answer_ids)):]
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids[:]
    return input_ids, labels


def make_batch(rows, tokenizer, max_len, device):
    encoded = [encode_row(r, tokenizer, max_len) for r in rows]
    width = max(len(x[0]) for x in encoded)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    ids, masks, labels = [], [], []
    for x, y in encoded:
        n = width - len(x)
        ids.append([pad] * n + x)
        masks.append([0] * n + [1] * len(x))
        labels.append([-100] * n + y)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(masks, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def latest_checkpoint(out_dir):
    checkpoints = []
    for p in Path(out_dir).glob("checkpoint-*"):
        state = p / "training_state.pt"
        if p.is_dir() and state.exists():
            try:
                step = int(p.name.rsplit("-", 1)[1])
                checkpoints.append((step, p))
            except ValueError:
                pass
    return max(checkpoints, default=(None, None))[1]


def save_checkpoint(model, tokenizer, optimizer, scheduler, out_dir, step, epoch, row_index, args):
    target = Path(out_dir) / f"checkpoint-{step}"
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target)
    tokenizer.save_pretrained(target)
    state = {
        "step": step,
        "epoch": epoch,
        "row_index": row_index,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng_python": random.getstate(),
        "rng_torch": torch.get_rng_state(),
        "args": vars(args),
    }
    torch.save(state, target / "training_state.pt")
    # Keep two recent checkpoints so a partially written newest one is recoverable.
    checkpoints = sorted(Path(out_dir).glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    for old in checkpoints[:-2]:
        shutil.rmtree(old)
    print(f"checkpoint saved: {target}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="cad-agent-lora")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=1, help="CPU microbatch size")
    ap.add_argument("--accum", type=int, default=8, help="microbatches per optimizer update")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_steps", type=int, default=-1, help="optimizer updates; useful for a smoke run")
    ap.add_argument("--save_steps", type=int, default=10)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", help="cpu by default; explicitly use cuda to enable GPU")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.bs < 1 or args.accum < 1 or args.epochs <= 0 or args.max_len < 16 or args.save_steps < 1 or args.lora_r < 1:
        ap.error("bs, accum, max_len, save_steps, and lora_r must be positive; epochs must be > 0")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        ap.error("CUDA was requested but is unavailable")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = latest_checkpoint(out_dir) if args.resume else None
    if args.resume and resume_dir is None:
        ap.error(f"--resume requested but no checkpoint exists in {out_dir}")

    model_name = args.model
    if resume_dir:
        adapter_cfg = json.loads((resume_dir / "adapter_config.json").read_text())
        model_name = adapter_cfg["base_model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(resume_dir or model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    if resume_dir:
        model = PeftModel.from_pretrained(model, resume_dir, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05,
            target_modules="all-linear", task_type="CAUSAL_LM",
        ))
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.to(device)
    model.train()

    rows = read_rows(Path(args.data) / "train.jsonl")
    if not rows:
        ap.error("training data is empty")
    microbatches_per_epoch = math.ceil(len(rows) / args.bs)
    updates_per_epoch = math.ceil(microbatches_per_epoch / args.accum)
    total_updates = args.max_steps if args.max_steps > 0 else updates_per_epoch * args.epochs
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.05, 1 - step / max(1, total_updates)))
    start_epoch, start_row, global_step = 0, 0, 0
    if resume_dir:
        state = torch.load(resume_dir / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, start_row, global_step = state["epoch"], state["row_index"], state["step"]
        random.setstate(state["rng_python"])
        torch.set_rng_state(state["rng_torch"])
        print(f"resuming {resume_dir} at optimizer step {global_step}", flush=True)

    print(f"device={device}; base={model_name}; examples={len(rows)}; updates={total_updates}; trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    running_loss, accum_count = 0.0, 0
    epoch = start_epoch
    while epoch < args.epochs and not (args.max_steps > 0 and global_step >= args.max_steps):
        order = list(range(len(rows)))
        random.Random(args.seed + epoch).shuffle(order)
        pos = start_row if epoch == start_epoch else 0
        while pos < len(order):
            indices = order[pos:pos + args.bs]
            batch = make_batch([rows[i] for i in indices], tokenizer, args.max_len, device)
            loss = model(**batch).loss
            (loss / args.accum).backward()
            running_loss += float(loss.detach())
            accum_count += 1
            pos += len(indices)
            end_epoch = pos >= len(order)
            if accum_count >= args.accum or end_epoch:
                if accum_count < args.accum:
                    correction = args.accum / accum_count
                    for parameter in model.parameters():
                        if parameter.requires_grad and parameter.grad is not None:
                            parameter.grad.mul_(correction)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                print(f"step {global_step}/{total_updates} loss={running_loss / accum_count:.4f} lr={scheduler.get_last_lr()[0]:.2g}", flush=True)
                running_loss, accum_count = 0.0, 0
                next_epoch, next_pos = (epoch + 1, 0) if end_epoch else (epoch, pos)
                if global_step % args.save_steps == 0 or global_step >= total_updates:
                    save_checkpoint(model, tokenizer, optimizer, scheduler, out_dir, global_step, next_epoch, next_pos, args)
                if args.max_steps > 0 and global_step >= args.max_steps:
                    epoch = args.epochs
                    break
        if epoch < args.epochs:
            epoch += 1
            start_row = 0

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"saved final LoRA adapter to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
