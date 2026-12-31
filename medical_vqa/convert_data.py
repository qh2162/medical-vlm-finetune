#!/usr/bin/env python3
"""Convert raw VQA-RAD / SLAKE downloads to LLaMA-Factory ShareGPT format.

Author: Qiao Huang

Official splits only. Outputs, per dataset, under --out:
    <dataset>_train.json        ShareGPT records for LLaMA-Factory
    <dataset>_val.json          VQA-RAD internal val / SLAKE official val
    <dataset>_test.jsonl        evaluation records (question/gold/type/...)
    images/<dataset>/...        copied (or symlinked) images
    dataset_info_snippet.json   registration entries for LLaMA-Factory
    conversion_report.json      counts, class balance, majority floor

Raw layouts handled:
  VQA-RAD (OSF release): one JSON list ("VQA_RAD Dataset Public.json")
    with image_name / question / answer / answer_type / question_type and
    phrase_type ("test_freeform"/"test_para" = test split, else train).
    A "split" field with train/test values is also accepted.
    Images in "VQA_RAD Image Folder/" or any flat folder of .jpg files.
  SLAKE (med-vqa.com release): train.json / val.json / test.json with
    img_name / question / answer / q_lang / answer_type; images under
    imgs/ (possibly nested per body part). English subset only.
    NOTE: every SLAKE image file is named source.jpg, distinguished only
    by its parent folder (imgs/xmlabNNN/source.jpg), and img_name carries
    that folder. Image identity is therefore the full relative path,
    never the basename; copied files are flattened to xmlabNNN_source.jpg.
    Indexing by basename alone collapses all records onto one image.

If the layout is not recognized the script stops and prints exactly what
it found, so the mismatch is visible in one screenshot.

Usage:
    python convert_data.py --vqa-rad-dir raw/vqa_rad --slake-dir raw/slake \
        --out data
    python convert_data.py --slake-dir raw/slake --out data --symlink
"""

import argparse
import json
import os
import random
import shutil
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
VQA_RAD_VAL_SIZE = 189
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
PROMPT_SUFFIX = " Answer with a short phrase."

ARTICLES = {"a", "an", "the"}
YES_VARIANTS = {"yes", "yeah", "yep", "true", "present"}
NO_VARIANTS = {"no", "nope", "false", "absent", "none"}


def normalize_answer(text):
    """Lowercase, strip punctuation and articles, unify yes/no."""
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [t for t in text.split() if t not in ARTICLES]
    text = " ".join(tokens)
    if text in YES_VARIANTS:
        return "yes"
    if text in NO_VARIANTS:
        return "no"
    return text


def die(message):
    sys.exit(f"ERROR: {message}")


def load_json_list(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("data", "annotations", "records"):
            if isinstance(data.get(key), list):
                return data[key]
        die(f"{path}: expected a JSON list, found a dict with keys "
            f"{sorted(data.keys())}")
    if not isinstance(data, list):
        die(f"{path}: expected a JSON list, found {type(data).__name__}")
    return data


def normalize_image_ref(ref):
    """Annotation image reference as a posix relative path.

    Keeps the parent folder: SLAKE references look like
    "xmlab102/source.jpg" and the folder is the only thing that
    distinguishes one image from another. Stripping to the basename
    (the old behaviour) made every SLAKE record point at the same file.
    """
    ref = str(ref).strip().replace("\\", "/")
    parts = [p for p in ref.split("/") if p not in ("", ".")]
    if ref.startswith("/") and len(parts) > 2:
        # Absolute path in the annotation: keep parent folder + filename,
        # which is enough to stay unique for the layouts handled here.
        parts = parts[-2:]
    return "/".join(parts)


def index_images(root):
    """Map relative path (posix, from root) -> path for every image.

    Keyed by full relative path, never basename alone: datasets such as
    SLAKE reuse one basename (source.jpg) for hundreds of images.
    """
    root = Path(root)
    index = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            index[path.relative_to(root).as_posix()] = path
    return index


def resolve_image(image_index, image_ref):
    """Resolve an annotation reference to an indexed image path.

    Exact relative-path match first, then a unique suffix match (the
    annotation says "xmlab102/source.jpg", the file lives at
    "imgs/xmlab102/source.jpg"). Returns None if not found. An ambiguous
    reference -- e.g. a bare "source.jpg" matching many folders -- is a
    hard error: guessing would silently pair questions with wrong images.
    """
    if image_ref in image_index:
        return image_index[image_ref]
    matches = [path for rel, path in image_index.items()
               if rel.endswith("/" + image_ref)]
    if len(matches) > 1:
        die(f"ambiguous image reference {image_ref!r}: matches "
            f"{len(matches)} files, e.g. "
            f"{sorted(str(m) for m in matches)[:5]}. The annotation must "
            f"carry enough of the path to identify one image.")
    return matches[0] if matches else None


def copied_image_name(image_ref):
    """Unique flat filename for a copied image.

    "xmlab102/source.jpg" -> "xmlab102_source.jpg"; a bare unique name
    such as VQA-RAD's "synpic39086.jpg" is unchanged.
    """
    return image_ref.replace("/", "_")


def place_image(src, dest_dir, symlink, dest_name):
    dest = dest_dir / dest_name
    if dest.exists() or dest.is_symlink():
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    if symlink:
        os.symlink(src.resolve(), dest)
    else:
        shutil.copy2(src, dest)
    return dest


def to_sharegpt(record, image_rel_path):
    return {
        "messages": [
            {"role": "user",
             "content": f"<image>{record['question']}{PROMPT_SUFFIX}"},
            {"role": "assistant", "content": record["answer"]},
        ],
        "images": [image_rel_path],
    }


def class_balance(records):
    """Yes/no counts among closed questions."""
    counts = Counter(
        r["answer"] for r in records
        if r["answer_type"] == "closed" and r["answer"] in ("yes", "no")
    )
    total = counts["yes"] + counts["no"]
    return {
        "closed_yes": counts["yes"],
        "closed_no": counts["no"],
        "yes_ratio": round(counts["yes"] / total, 4) if total else None,
    }


def majority_floor(train_records, test_records):
    """Accuracy of always answering the train majority class, on test."""
    train_closed = [r["answer"] for r in train_records
                    if r["answer_type"] == "closed"]
    test_closed = [r["answer"] for r in test_records
                   if r["answer_type"] == "closed"]
    if not train_closed or not test_closed:
        return {"majority_answer": None, "test_closed_accuracy": None}
    majority = Counter(train_closed).most_common(1)[0][0]
    acc = sum(1 for a in test_closed if a == majority) / len(test_closed)
    return {
        "majority_answer": majority,
        "test_closed_accuracy": round(acc, 4),
        "n_test_closed": len(test_closed),
    }


def split_stats(records):
    types = Counter(r["answer_type"] for r in records)
    return {
        "n": len(records),
        "open": types.get("open", 0),
        "closed": types.get("closed", 0),
        "images": len({r["image_name"] for r in records}),
        "class_balance": class_balance(records),
    }


def write_outputs(name, splits, image_index, out_dir, symlink):
    """splits: dict split_name -> records. Train/val -> ShareGPT JSON,
    test -> JSONL for eval_zeroshot.py / score.py.

    Image identity is guarded end to end: distinct source images must
    land on distinct copied paths. A collision (the SLAKE source.jpg
    failure mode) aborts the conversion instead of silently pairing
    questions with the wrong image.
    """
    img_dest = out_dir / "images" / name
    missing = set()
    dest_by_source = {}   # resolved source path -> copied rel path
    source_by_dest = {}   # copied rel path -> resolved source path

    def rel_path_for(record):
        src = resolve_image(image_index, record["image_name"])
        dest_name = copied_image_name(record["image_name"])
        rel = f"images/{name}/{dest_name}"
        if src is None:
            missing.add(record["image_name"])
            return rel
        src_key = str(src.resolve())
        if src_key in dest_by_source:
            # Same source image referenced again (possibly via a
            # differently-spelled path): reuse its copied file.
            return dest_by_source[src_key]
        previous = source_by_dest.setdefault(rel, src_key)
        if previous != src_key:
            die(f"image collision in {name}: {rel} would hold both "
                f"{previous} and {src_key}. Copied filenames must be "
                f"unique per source image; check copied_image_name().")
        place_image(src, img_dest, symlink, dest_name)
        dest_by_source[src_key] = rel
        return rel

    for split, records in splits.items():
        if split == "test":
            path = out_dir / f"{name}_test.jsonl"
            with open(path, "w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps({
                        "id": r["id"],
                        "image": rel_path_for(r),
                        "question": r["question"],
                        "gold": r["answer"],
                        "answer_type": r["answer_type"],
                        "category": r.get("category"),
                    }) + "\n")
            print(f"  wrote {path} ({len(records)} records)")
        else:
            path = out_dir / f"{name}_{split}.json"
            sharegpt = [to_sharegpt(r, rel_path_for(r)) for r in records]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(sharegpt, f, indent=1)
            print(f"  wrote {path} ({len(records)} records)")

    # Regression guard: one copied path per distinct source image, and
    # records referencing different source images got different paths.
    assert len(dest_by_source) == len(source_by_dest), (
        f"{name}: {len(dest_by_source)} distinct source images but "
        f"{len(source_by_dest)} distinct copied paths")
    # Spot-check: every copied path exists and holds its own source.
    for src_key, rel in dest_by_source.items():
        copied = out_dir / rel
        if not copied.exists():
            die(f"{name}: copied image missing on disk: {copied} "
                f"(source {src_key})")
        if not symlink and copied.stat().st_size != \
                Path(src_key).stat().st_size:
            die(f"{name}: copied image {copied} size differs from "
                f"source {src_key}; wrong file was copied.")
    print(f"  images copied: {len(dest_by_source)} distinct source "
          f"images -> {len(source_by_dest)} distinct files")
    if missing:
        print(f"  WARNING: {len(missing)} referenced images not found, "
              f"e.g. {sorted(missing)[:5]}")
    return sorted(missing)


# ---------------------------------------------------------------- VQA-RAD

def find_vqa_rad_json(root):
    candidates = sorted(Path(root).rglob("*.json"))
    for path in candidates:
        if "vqa" in path.name.lower() or "dataset" in path.name.lower():
            return path
    if len(candidates) == 1:
        return candidates[0]
    die(f"VQA-RAD: could not identify the annotation JSON under {root}. "
        f"JSON files found: {[str(c) for c in candidates]}")


def convert_vqa_rad(root, out_dir, symlink):
    print(f"VQA-RAD: reading {root}")
    json_path = find_vqa_rad_json(root)
    raw = load_json_list(json_path)
    print(f"  annotation file: {json_path} ({len(raw)} records)")
    if not raw:
        die("VQA-RAD: annotation file is empty")
    fields = set(raw[0].keys())
    required = {"question", "answer"}
    image_field = next(
        (f for f in ("image_name", "img_name", "image") if f in fields), None)
    if not required.issubset(fields) or image_field is None:
        die(f"VQA-RAD: unexpected record layout. Fields found: "
            f"{sorted(fields)}. Expected image_name/img_name, question, "
            f"answer, answer_type.")
    has_phrase = "phrase_type" in fields
    has_split = "split" in fields
    if not has_phrase and not has_split:
        die(f"VQA-RAD: no split information. Fields found: {sorted(fields)}. "
            f"Expected 'phrase_type' (official OSF release) or 'split'. "
            f"Refusing to invent a split.")

    records = {"train": [], "test": []}
    dropped_empty = 0
    for i, rec in enumerate(raw):
        answer = normalize_answer(rec.get("answer"))
        if not answer:
            dropped_empty += 1
            continue
        if has_split and str(rec.get("split", "")).lower() in ("train", "test"):
            split = str(rec["split"]).lower()
        elif str(rec.get("phrase_type", "")).lower().startswith("test"):
            split = "test"
        else:
            split = "train"
        atype = str(rec.get("answer_type", "")).strip().lower()
        if atype not in ("open", "closed"):
            atype = "closed" if answer in ("yes", "no") else "open"
        records[split].append({
            "id": rec.get("qid", i),
            "image_name": normalize_image_ref(rec[image_field]),
            "question": str(rec["question"]).strip(),
            "answer": answer,
            "answer_type": atype,
            "category": rec.get("question_type"),
        })
    print(f"  official split: train={len(records['train'])} "
          f"test={len(records['test'])} dropped_empty={dropped_empty}")
    if not records["test"]:
        die("VQA-RAD: zero test records after split detection; "
            "check phrase_type/split values in the raw file.")

    # Internal val: 189 QA grouped by image ID, fixed seed. Whole images
    # move to val so no image appears in both train and val.
    by_image = defaultdict(list)
    for r in records["train"]:
        by_image[r["image_name"]].append(r)
    image_names = sorted(by_image)
    random.Random(SEED).shuffle(image_names)
    val, val_images = [], set()
    for name in image_names:
        if len(val) >= VQA_RAD_VAL_SIZE:
            break
        val.extend(by_image[name])
        val_images.add(name)
    train = [r for r in records["train"]
             if r["image_name"] not in val_images]
    print(f"  internal val carve-out: val={len(val)} QA from "
          f"{len(val_images)} images, remaining train={len(train)}")

    image_index = index_images(root)
    print(f"  images found under {root}: {len(image_index)}")
    splits = {"train": train, "val": val, "test": records["test"]}
    missing = write_outputs("vqa_rad", splits, image_index, out_dir, symlink)
    return {
        "splits": {k: split_stats(v) for k, v in splits.items()},
        "majority_floor": majority_floor(train, records["test"]),
        "dropped_empty_answers": dropped_empty,
        "missing_images": missing,
        "note": "Official split is question-level (phrase_type); the same "
                "image may appear in train and test. Internal val is "
                "image-disjoint from train (seed 42).",
    }


# ------------------------------------------------------------------ SLAKE

def convert_slake(root, out_dir, symlink):
    print(f"SLAKE: reading {root}")
    split_files = {}
    for split in ("train", "val", "test"):
        matches = sorted(Path(root).rglob(f"{split}.json"))
        # Prefer the shallowest match (avoid nested copies).
        matches.sort(key=lambda p: len(p.parts))
        if not matches:
            found = [str(p) for p in sorted(Path(root).rglob("*.json"))][:20]
            die(f"SLAKE: {split}.json not found under {root}. "
                f"JSON files found: {found}")
        split_files[split] = matches[0]

    splits = {}
    dropped = {}
    for split, path in split_files.items():
        raw = load_json_list(path)
        if not raw:
            die(f"SLAKE: {path} is empty")
        fields = set(raw[0].keys())
        image_field = next(
            (f for f in ("img_name", "image_name", "image") if f in fields),
            None)
        if image_field is None or "question" not in fields \
                or "answer" not in fields:
            die(f"SLAKE: unexpected record layout in {path}. Fields found: "
                f"{sorted(fields)}. Expected img_name, question, answer, "
                f"q_lang, answer_type.")
        records, n_chinese, n_empty = [], 0, 0
        for i, rec in enumerate(raw):
            lang = str(rec.get("q_lang", "en")).strip().lower()
            if lang not in ("en", "eng", "english"):
                n_chinese += 1
                continue
            answer = normalize_answer(rec.get("answer"))
            if not answer:
                n_empty += 1
                continue
            atype = str(rec.get("answer_type", "")).strip().lower()
            if atype not in ("open", "closed"):
                atype = "closed" if answer in ("yes", "no") else "open"
            records.append({
                "id": rec.get("qid", i),
                "image_name": normalize_image_ref(rec[image_field]),
                "question": str(rec["question"]).strip(),
                "answer": answer,
                "answer_type": atype,
                "category": rec.get("content_type") or rec.get("category"),
            })
        splits[split] = records
        dropped[split] = {"non_english": n_chinese, "empty_answer": n_empty}
        print(f"  {split}: {len(records)} English records "
              f"(dropped {n_chinese} non-English, {n_empty} empty answer) "
              f"from {path}")

    image_index = index_images(root)
    print(f"  images found under {root}: {len(image_index)}")
    missing = write_outputs("slake", splits, image_index, out_dir, symlink)
    return {
        "splits": {k: split_stats(v) for k, v in splits.items()},
        "majority_floor": majority_floor(splits["train"], splits["test"]),
        "dropped": dropped,
        "missing_images": missing,
        "note": "English subset only (q_lang filter), official splits.",
    }


# ------------------------------------------------------------------- main

def dataset_info_snippet(names):
    snippet = {}
    for name in names:
        for split in ("train", "val"):
            snippet[f"{name}_{split}"] = {
                "file_name": f"{name}_{split}.json",
                "formatting": "sharegpt",
                "columns": {"messages": "messages", "images": "images"},
                "tags": {
                    "role_tag": "role",
                    "content_tag": "content",
                    "user_tag": "user",
                    "assistant_tag": "assistant",
                },
            }
    return snippet


def print_report(name, report):
    print(f"\n{name} summary")
    for split, stats in report["splits"].items():
        bal = stats["class_balance"]
        print(f"  {split:<5s} n={stats['n']:<6d} open={stats['open']:<6d} "
              f"closed={stats['closed']:<6d} images={stats['images']:<5d} "
              f"closed yes/no={bal['closed_yes']}/{bal['closed_no']} "
              f"(yes ratio {bal['yes_ratio']})")
    floor = report["majority_floor"]
    print(f"  majority-class floor on test closed: "
          f"always '{floor['majority_answer']}' -> "
          f"{floor['test_closed_accuracy']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vqa-rad-dir", help="raw VQA-RAD download folder")
    parser.add_argument("--slake-dir", help="raw SLAKE download folder")
    parser.add_argument("--out", default="data", help="output folder")
    parser.add_argument("--symlink", action="store_true",
                        help="symlink images instead of copying")
    args = parser.parse_args()
    if not args.vqa_rad_dir and not args.slake_dir:
        parser.error("give at least one of --vqa-rad-dir / --slake-dir")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report, names = {}, []
    if args.vqa_rad_dir:
        report["vqa_rad"] = convert_vqa_rad(
            args.vqa_rad_dir, out_dir, args.symlink)
        names.append("vqa_rad")
    if args.slake_dir:
        report["slake"] = convert_slake(args.slake_dir, out_dir, args.symlink)
        names.append("slake")

    snippet_path = out_dir / "dataset_info_snippet.json"
    with open(snippet_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info_snippet(names), f, indent=2)
    print(f"\nwrote {snippet_path} "
          f"(merge into LLaMA-Factory data/dataset_info.json; file_name "
          f"paths are relative to that data folder)")

    report_path = out_dir / "conversion_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {report_path}")

    for name in names:
        print_report(name, report[name])
    print("\nDone. Check the counts against the plan before training: "
          "VQA-RAD train pool 1797 / test 451; SLAKE English train 4919 "
          "(4918 after empty-answer drop) / val 1053 / test 1061. "
          "Small deviations can come from dataset cleanup revisions; "
          "large ones mean the wrong download.")


if __name__ == "__main__":
    main()
