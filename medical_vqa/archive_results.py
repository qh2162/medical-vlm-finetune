#!/usr/bin/env python3
"""Pack evaluation results into a single archive file for safekeeping.

Author: Qiao Huang

Why this exists: on 2026-12-26 a completed VQA-RAD LoRA run lived
only in a Kaggle session's the session working directory. The session died, the
filesystem was wiped, and the predictions, metrics, cost ledger,
bad-case slice, and adapter were all lost -- only notebook cell
outputs survived. Results that exist only inside an ephemeral
session do not exist. Run this at the end of every training/eval
cell, then Save Version or download the single archive file, and
record the printed sha256 in the notebook output / chat so the
archive can be verified later.

Bundled by default (from --results-dir, non-recursive):
  *predictions*.jsonl   per-row predictions (baseline and post-LoRA)
  *metrics*.json        strict / normalized / judge metrics
  cost_ledger.json      cost + provenance ledger
  bad_case_ids.json     locked bad-case slice
  bad_case_backfill.json
  dual_*.json, diff_*.json   normalized-track re-scores
  judge*.json, judged*.jsonl, judge_cache.json
  *.log                 training logs
  conversion_report.json (if present)

The archive contains a MANIFEST.json with every file's size and
sha256, a UTC timestamp, and provenance fields lifted from
cost_ledger.json when present (dataset, model, config summary,
resume_mode). The final adapter directory can be included with
--include-adapter; it is stored under adapter/<dirname>/.

Usage:
    python archive_results.py --results-dir the session working directory/results \
        --out the session working directory/results_archive.tar.gz
    python archive_results.py --results-dir results \
        --out results_archive.tar.gz \
        --include-adapter saves/qwen25vl3b/lora/vqa_rad_final
"""

import argparse
import datetime
import hashlib
import io
import json
import os
import sys
import tarfile

PATTERNS = (
    "*predictions*.jsonl",
    "*metrics*.json",
    "cost_ledger.json",
    "bad_case_ids.json",
    "bad_case_backfill.json",
    "dual_*.json",
    "diff_*.json",
    "judge*.json",
    "judged*.jsonl",
    "judge_cache.json",
    "*.log",
    "conversion_report.json",
)

# Provenance fields copied from cost_ledger.json into the manifest
# when present. Anything absent is recorded as null, never invented.
LEDGER_PROVENANCE_KEYS = (
    "dataset",
    "model",
    "model_tag",
    "config",
    "config_summary",
    "resume_mode",
    "save_only_model",
    "precision",
    "dtype",
    "image_max_pixels",
    "final_eval_loss",
    "archived_baseline_note",
)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_results(results_dir, out_path):
    """Files in results_dir matching PATTERNS, deduped and sorted.

    The archive itself is excluded if it lives inside results_dir.
    """
    import fnmatch

    out_abs = os.path.abspath(out_path)
    matched = {}
    for name in sorted(os.listdir(results_dir)):
        path = os.path.join(results_dir, name)
        if not os.path.isfile(path):
            continue
        if os.path.abspath(path) == out_abs:
            continue
        if any(fnmatch.fnmatch(name, pat) for pat in PATTERNS):
            matched[name] = path
    return [matched[name] for name in sorted(matched)]


def collect_adapter(adapter_path):
    """(arcname, path) pairs for an adapter file or directory."""
    if os.path.isfile(adapter_path):
        return [(os.path.join("adapter", os.path.basename(adapter_path)),
                 adapter_path)]
    pairs = []
    base = os.path.basename(os.path.normpath(adapter_path))
    for root, _dirs, files in os.walk(adapter_path):
        for name in sorted(files):
            path = os.path.join(root, name)
            rel = os.path.relpath(path, adapter_path)
            pairs.append((os.path.join("adapter", base, rel), path))
    return sorted(pairs)


def ledger_provenance(results_dir):
    ledger_path = os.path.join(results_dir, "cost_ledger.json")
    provenance = {key: None for key in LEDGER_PROVENANCE_KEYS}
    if not os.path.isfile(ledger_path):
        return provenance
    try:
        with open(ledger_path, encoding="utf-8") as f:
            ledger = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        provenance["cost_ledger_unreadable"] = str(exc)
        return provenance
    if isinstance(ledger, dict):
        for key in LEDGER_PROVENANCE_KEYS:
            if key in ledger:
                provenance[key] = ledger[key]
    return provenance


def build_archive(results_dir, out_path, adapter_paths=()):
    if not os.path.isdir(results_dir):
        sys.exit(f"results dir not found: {results_dir}")

    entries = [(os.path.basename(p), p)
               for p in collect_results(results_dir, out_path)]
    for adapter_path in adapter_paths:
        if not os.path.exists(adapter_path):
            sys.exit(f"adapter path not found: {adapter_path}")
        entries.extend(collect_adapter(adapter_path))
    if not entries:
        sys.exit(f"no result files matched in {results_dir}; "
                 "nothing archived")

    manifest = {
        "created_at_utc": datetime.datetime.now(
            datetime.timezone.utc).isoformat(timespec="seconds"),
        "results_dir": os.path.basename(
            os.path.normpath(os.path.abspath(results_dir))),
        "provenance": ledger_provenance(results_dir),
        "files": [
            {"arcname": arcname,
             "size_bytes": os.path.getsize(path),
             "sha256": sha256_of(path)}
            for arcname, path in entries
        ],
    }

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    manifest_bytes = json.dumps(manifest, indent=2,
                                ensure_ascii=False).encode("utf-8")
    with tarfile.open(out_path, "w:gz") as tar:
        info = tarfile.TarInfo("MANIFEST.json")
        info.size = len(manifest_bytes)
        info.mtime = int(datetime.datetime.now(
            datetime.timezone.utc).timestamp())
        tar.addfile(info, io.BytesIO(manifest_bytes))
        for arcname, path in entries:
            tar.add(path, arcname=arcname)

    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", required=True,
                        help="directory holding predictions/metrics/etc.")
    parser.add_argument("--out", required=True,
                        help="archive path to write (.tar.gz)")
    parser.add_argument("--include-adapter", action="append", default=[],
                        metavar="PATH",
                        help="adapter file/dir to bundle under adapter/ "
                             "(repeatable)")
    args = parser.parse_args()

    manifest = build_archive(args.results_dir, args.out,
                             args.include_adapter)
    size = os.path.getsize(args.out)
    print(f"archived {len(manifest['files'])} files "
          f"from {args.results_dir}")
    for entry in manifest["files"]:
        print(f"  {entry['arcname']}  {entry['size_bytes']} bytes  "
              f"sha256={entry['sha256'][:16]}...")
    print(f"archive: {args.out}")
    print(f"size_bytes: {size}")
    print(f"sha256: {sha256_of(args.out)}")
    print("Next: Save Version or download this single file now. "
          "Do not leave results only in the session filesystem.")


if __name__ == "__main__":
    main()
