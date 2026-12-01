"""Generate CAD trace predictions from a saved LoRA adapter, on CPU or CUDA."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="defaults to the base recorded in adapter_config.json")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--out", default="preds.jsonl")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    args = ap.parse_args()
    if args.bs < 1 or args.n < 0:
        ap.error("--bs must be positive and --n nonnegative")

    adapter = Path(args.adapter)
    try:
        adapter_config = json.loads((adapter / "adapter_config.json").read_text())
        base = args.base or adapter_config["base_model_name_or_path"]
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        ap.error(f"cannot read adapter_config.json (or --base is missing): {exc}")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        ap.error("CUDA was requested but is unavailable")

    tokenizer = AutoTokenizer.from_pretrained(adapter)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, adapter).to(device)
    model.eval()

    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][:args.n]
    with open(args.out, "w", encoding="utf-8") as out_file:
        for i in range(0, len(rows), args.bs):
            chunk = rows[i:i + args.bs]
            texts = [tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in chunk]
            encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
            with torch.inference_mode():
                generated = model.generate(
                    **encoded, max_new_tokens=args.max_new, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            prompt_width = encoded["input_ids"].shape[1]
            for row, token_ids in zip(chunk, generated):
                text = tokenizer.decode(token_ids[prompt_width:], skip_special_tokens=True).strip()
                result = dict(row)
                result["gold"] = row.get("completion", [])
                result["completion"] = [{"role": "assistant", "content": text}]
                out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"{min(i + args.bs, len(rows))}/{len(rows)}", flush=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
