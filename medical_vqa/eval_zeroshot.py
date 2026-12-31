#!/usr/bin/env python3
"""Zero-shot baseline evaluation for Qwen2.5-VL-3B-Instruct.

Author: Qiao Huang

Loads the base model with transformers directly (no LLaMA-Factory),
greedy decoding, max 16 new tokens, batch size 1. Two prompt modes:

  plain   same user prompt as the LoRA training data
  format  adds a system prompt demanding a one-to-three-word answer;
          separates format-learning gains from perception gains

Input is a test JSONL from convert_data.py (id/image/question/gold/
answer_type/category). Image paths resolve relative to the JSONL file's
folder first, then the current working directory.

Also used for post-LoRA inference via --adapter (PEFT adapter folder),
so zero-shot and fine-tuned numbers come from identical code.

Usage:
    python eval_zeroshot.py --test data/vqa_rad_test.jsonl --mode plain
    python eval_zeroshot.py --test data/slake_test.jsonl --mode format \
        --limit 20
    python eval_zeroshot.py --test data/vqa_rad_test.jsonl --mode plain \
        --adapter saves/qwen25vl3b/lora/vqa_rad --tag lora_vqa_rad
"""

import argparse
import json
import sys
import time
from pathlib import Path

from score import format_summary, score_records

PROMPT_SUFFIX = " Answer with a short phrase."
FORMAT_SYSTEM_PROMPT = (
    "You are a medical visual question answering system. "
    "Answer with one to three words only. No explanation, no punctuation."
)
BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
# Pinned HF revision (prospective, recorded 2026-12-31; the revision
# used for the reported runs was not recorded). Applied only when
# --model is the base model; local adapter paths are unpinned.
BASE_MODEL_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"


def load_test_records(path, limit):
    records = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for field in ("image", "question", "gold", "answer_type"):
                if field not in rec:
                    sys.exit(f"{path}:{lineno}: missing field '{field}'. "
                             f"Fields found: {sorted(rec.keys())}")
            records.append(rec)
    if limit:
        records = records[:limit]
    if not records:
        sys.exit(f"{path}: no records")
    return records


def resolve_image(image_value, test_path):
    candidates = [Path(test_path).parent / image_value, Path(image_value)]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    sys.exit(f"image not found: {image_value} "
             f"(tried {[str(c) for c in candidates]})")


def build_messages(record, mode, image_path):
    messages = []
    if mode == "format":
        messages.append({"role": "system", "content": FORMAT_SYSTEM_PROMPT})
    messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": image_path},
            {"type": "text",
             "text": record["question"] + PROMPT_SUFFIX},
        ],
    })
    return messages


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test", required=True, help="test JSONL path")
    parser.add_argument("--mode", choices=("plain", "format"),
                        default="plain")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--adapter",
                        help="optional PEFT LoRA adapter folder")
    parser.add_argument("--tag",
                        help="label for output files (default: mode, or "
                             "lora_<mode> with --adapter)")
    parser.add_argument("--limit", type=int, default=0,
                        help="evaluate only the first N records (smoke test)")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16"),
                        default="auto",
                        help="inference precision; auto = bf16 where the "
                             "GPU supports it (Ampere+), else fp16 "
                             "(e.g. Kaggle T4, which has no bf16)")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--image-max-pixels", type=int, default=589824,
                        help="cap on image pixels fed to the processor; "
                             "must match the training image_max_pixels "
                             "for a clean comparison (default 589824, "
                             "the main-run training value). Recorded "
                             "in the metrics JSON.")
    args = parser.parse_args()

    records = load_test_records(args.test, args.limit)
    dataset = Path(args.test).stem.replace("_test", "")
    tag = args.tag or (f"lora_{args.mode}" if args.adapter else args.mode)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"{dataset}_{tag}_predictions.jsonl"
    metrics_path = out_dir / f"{dataset}_{tag}_metrics.json"

    # Imported here so --help and argument errors work without torch.
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if args.dtype == "auto":
        dtype_name = ("bf16" if torch.cuda.is_available()
                      and torch.cuda.is_bf16_supported() else "fp16")
    else:
        dtype_name = args.dtype
    torch_dtype = (torch.bfloat16 if dtype_name == "bf16"
                   else torch.float16)

    print(f"dataset={dataset} mode={args.mode} n={len(records)} "
          f"model={args.model} adapter={args.adapter or 'none'} "
          f"dtype={dtype_name}")
    print(f"loading model ({dtype_name})...")
    revision = BASE_MODEL_REVISION if args.model == BASE_MODEL else None
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, revision=revision, trust_remote_code=False,
        torch_dtype=torch_dtype, device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(
        args.model, revision=revision, trust_remote_code=False)
    # Pin eval resolution explicitly: the processor default is not the
    # training image_max_pixels, and an unrecorded eval resolution
    # makes resolution ablations uninterpretable.
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None and hasattr(image_processor, "max_pixels"):
        image_processor.max_pixels = args.image_max_pixels
    else:
        sys.exit("processor exposes no image_processor.max_pixels; "
                 "cannot pin eval resolution")
    print(f"model loaded on {model.device}; starting inference")

    predictions = []
    start = time.time()
    with open(pred_path, "w", encoding="utf-8") as pred_file:
        for i, record in enumerate(records, 1):
            image_path = resolve_image(record["image"], args.test)
            messages = build_messages(record, args.mode, image_path)
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            image = Image.open(image_path).convert("RGB")
            inputs = processor(text=[text], images=[image],
                               return_tensors="pt").to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            new_tokens = generated[0][inputs["input_ids"].shape[1]:]
            answer = processor.tokenizer.decode(
                new_tokens, skip_special_tokens=True).strip()
            pred = {
                "id": record.get("id", i - 1),
                # Carry identity through: strict pairing checks the
                # full relative image path (every SLAKE file is
                # source.jpg) and the judge cache records provenance.
                # Files written before 2026-12-31 lack these fields.
                "image": record["image"],
                "dataset": record.get("dataset", dataset),
                "split": record.get("split", "test"),
                "model_tag": tag,
                "question": record["question"],
                "gold": record["gold"],
                "prediction": answer,
                "answer_type": record["answer_type"],
                "category": record.get("category"),
            }
            predictions.append(pred)
            pred_file.write(json.dumps(pred) + "\n")
            pred_file.flush()
            if i <= 5 or i % 25 == 0 or i == len(records):
                elapsed = time.time() - start
                print(f"[{i}/{len(records)}] gold={record['gold']!r} "
                      f"pred={answer!r} ({elapsed:.0f}s elapsed)")

    result = score_records(predictions)
    result.update({
        "dataset": dataset,
        "mode": args.mode,
        "model": args.model,
        "adapter": args.adapter,
        "dtype": dtype_name,
        "image_max_pixels": args.image_max_pixels,
        "limit": args.limit or None,
        "wall_seconds": round(time.time() - start, 1),
    })
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\n{dataset} / {tag} results")
    print(format_summary(result))
    print(f"\npredictions: {pred_path}")
    print(f"metrics:     {metrics_path}")
    print("Re-score anytime with: "
          f"python score.py {pred_path}")


if __name__ == "__main__":
    main()
