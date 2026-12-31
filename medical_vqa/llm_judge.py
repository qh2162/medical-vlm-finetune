#!/usr/bin/env python3
"""LLM-as-a-Judge semantic scoring for open medical VQA questions.

Author: Qiao Huang

Third evaluation track, for analysis and reporting only. The strict
lexical track (score.py) remains the headline, comparable metric; the
normalized track (normalize_medical.py) removes known lexical false
negatives deterministically. This judge estimates the residual semantic
accuracy that neither lexical track can see (granularity differences,
paraphrases outside the synonym table). Any write-up using these
numbers must report the judge model and rubric version alongside them,
and must not replace the strict number with the judge number.

The judge sees only (question, gold answer, predicted answer) -- never
the image -- so it grades answer equivalence, not visual correctness.
A prediction that happens to match the gold wording for the wrong
visual reason still counts correct here, exactly as in lexical scoring.

Provider: Gemini generateContent (model gemini-3.5-flash-lite) via
a GEMINI_API_KEY environment variable. Data is sent to generativelanguage.googleapis.com
and nowhere else. Free tier is roughly 500 requests/day; the 179
VQA-RAD open questions cost 179 calls, and verdicts are cached on disk
so reruns and overlapping runs are free -- including across sessions,
which matters because session filesystems are ephemeral (a completed
run was lost that way on 2026-12-26; keep judge_cache.json with the
archived results, see archive_results.py).

Cache (schema v2, judge_cache_strict.py): a verdict is stored under
"v2:prompt:<sha256>", a fingerprint of the entire rendered prompt
(rubric text + question + gold + prediction, exactly as sent) plus
the judge model, generation config, endpoint, and rubric version
label. Any change to any of those -- including rubric text edited
without bumping RUBRIC_VERSION, or question text changed under the
same dataset/split/model_tag/question_id -- is a miss, never a
silent stale reuse. The identity fields (record fields, or
--dataset / --split / --model-tag) are recorded in each entry as
provenance only; they no longer decide reuse.

Historical caches are preserved, not migrated: entries written
under the old named/content-hash keys (all 1,290 entries in the
historical judge_cache.json, which store no question and no prompt
hash) stay in the cache file untouched but are unverifiable under
v2 rules and are not reused. Their validity rests on question text
and the v1 rubric text never having changed during those runs,
which the cache itself cannot prove; reusing them requires
re-judging or an explicit, documented reconstruction assumption.
Judge results already computed from them are preserved unchanged.

Usage:
    python llm_judge.py predictions.jsonl --dry-run     # print prompts
    GEMINI_API_KEY=... python llm_judge.py predictions.jsonl \
        --dataset vqa_rad --split test --model-tag qwen25vl3b-lora \
        --out judge_metrics.json --judged-out judged.jsonl
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge_cache_strict  # noqa: E402
import score as strict  # noqa: E402

try:
    import normalize_medical
except ImportError:  # normalized agreement column is optional
    normalize_medical = None

MODEL_DEFAULT = "gemini-3.5-flash-lite"
HOST = "generativelanguage.googleapis.com"
RUBRIC_VERSION = "v1"
# Part of the v2 cache fingerprint: changing generation settings must
# not reuse verdicts produced under different settings.
GENERATION_CONFIG = {"temperature": 0}

RUBRIC = """You are grading a short answer to a medical visual question.
You do not see the image. Judge only whether the predicted answer is
semantically equivalent to the reference (gold) answer for this question.

Verdicts:
- "correct": the prediction identifies the same finding, structure,
  modality, plane, count, or location as the gold answer. Synonyms,
  abbreviations, and spelling variants count as correct. A more
  specific answer that correctly includes the gold finding counts as
  correct.
- "partially_correct": the prediction is in the right area but loses
  or blurs the specific finding (e.g. a broader category, the right
  organ but wrong structure, one of two required elements), or adds a
  wrong element alongside the right one.
- "incorrect": a different finding, structure, or location; a
  left/right flip is always incorrect; a yes/no contradiction is
  always incorrect; a generic answer that does not identify the
  finding is incorrect.

Question: {question}
Gold answer: {gold}
Predicted answer: {prediction}

Reply with JSON only, no other text:
{{"verdict": "correct" | "partially_correct" | "incorrect", """ + \
    '"reason": "<one short sentence>"}}'

VERDICT_SCORE = {"correct": 1.0, "partially_correct": 0.5,
                 "incorrect": 0.0}


def build_prompt(record):
    return RUBRIC.format(
        question=record.get("question", "(question not recorded)"),
        gold=record["gold"],
        prediction=record["prediction"],
    )


def _record_identity(record, dataset=None, split=None, model_tag=None):
    """(dataset, split, model_tag, question_id) for a record, or None.

    Record fields win; the keyword arguments fill gaps for files that
    do not carry them (the usual case: one predictions file is one
    dataset/split/model, named once on the command line). All four
    parts must be present for a complete provenance identity.
    """
    dataset = record.get("dataset") or dataset
    split = record.get("split") or split
    model_tag = record.get("model_tag") or record.get("model") or model_tag
    question_id = record.get("question_id", record.get("id"))
    if dataset and split and model_tag and question_id is not None:
        return str(dataset), str(split), str(model_tag), str(question_id)
    return None


def named_cache_key(record, dataset=None, split=None, model_tag=None):
    """Legacy (pre-v2) named key, kept only to identify old entries.

    It contains no prompt content and must not decide cache reuse;
    lookup_cache never consults it. Historical entries under such
    keys are preserved in the cache file but not reused.
    """
    identity = _record_identity(record, dataset, split, model_tag)
    if identity is None:
        return None
    return "named:" + "|".join(identity)


def content_cache_key(model, record):
    """Legacy (pre-v2) content hash, kept only to identify old entries.

    It hashes the rubric version label, not the rubric text, so it
    must not decide cache reuse; lookup_cache never consults it.
    """
    payload = json.dumps(
        [model, RUBRIC_VERSION, record.get("question", ""),
         record["gold"], record["prediction"]],
        ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prompt_fingerprint(model, record):
    """v2 fingerprint of the exact prompt this record would send."""
    return judge_cache_strict.prompt_hash(
        build_prompt(record), model, GENERATION_CONFIG, HOST,
        RUBRIC_VERSION)


def cache_key(model, record, dataset=None, split=None, model_tag=None):
    """v2 prompt-fingerprint key for a record.

    dataset/split/model_tag are accepted for call compatibility and
    recorded as entry provenance by store_cache; they are not part
    of the key, so identical prompts share a verdict and any prompt
    change misses regardless of identity fields.
    """
    del dataset, split, model_tag  # provenance only, never reuse keys
    return judge_cache_strict.cache_key(
        build_prompt(record), model, GENERATION_CONFIG, HOST,
        RUBRIC_VERSION)


def _identity_dict(record, dataset=None, split=None, model_tag=None):
    identity = _record_identity(record, dataset, split, model_tag)
    if identity is None:
        return None
    return {"dataset": identity[0], "split": identity[1],
            "model_tag": identity[2], "question_id": identity[3]}


def lookup_cache(cache, model, record, dataset=None, split=None,
                 model_tag=None):
    """Return (verdict, reason) on an exact v2 fingerprint match.

    Legacy named/content-hash entries are preserved in the cache but
    never reused (see module docstring).
    """
    del dataset, split, model_tag  # provenance only, never reuse keys
    return judge_cache_strict.lookup(
        cache, build_prompt(record), model, record, GENERATION_CONFIG,
        HOST, RUBRIC_VERSION)


def store_cache(cache, model, record, verdict, reason, dataset=None,
                split=None, model_tag=None):
    """Store a verdict under its v2 prompt-fingerprint key.

    Existing legacy entries are left untouched. Identity fields are
    recorded in the entry as provenance.
    """
    return judge_cache_strict.store(
        cache, build_prompt(record), model, record, verdict, reason,
        GENERATION_CONFIG, HOST, RUBRIC_VERSION,
        identity=_identity_dict(record, dataset, split, model_tag))


def load_cache(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(path, cache):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


def call_gemini(prompt, model, timeout=60):
    """One generateContent call. Returns the response text.

    The GEMINI_API_KEY environment variable is placed in the
    x-goog-api-key header and never printed or logged.
    """
    url = f"https://{HOST}/v1beta/models/{model}:generateContent"
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": GENERATION_CONFIG,
    }).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"},
        method="POST")
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        sys.exit("GEMINI_API_KEY is not set.")
    request.add_header("x-goog-api-key", api_key)
    opener = urllib.request.build_opener(_NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def call_with_backoff(prompt, model, max_retries=4):
    """Retry only on 429/5xx, with long backoff for free-tier limits."""
    delay = 30
    for attempt in range(max_retries + 1):
        try:
            return call_gemini(prompt, model)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503) \
                    or attempt == max_retries:
                detail = exc.read().decode("utf-8", "replace")[:300]
                raise SystemExit(f"Gemini HTTP {exc.code}: {detail}") from exc
            print(f"  HTTP {exc.code}; backing off {delay}s "
                  f"(retry {attempt + 1}/{max_retries})", flush=True)
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def parse_verdict(text):
    """Extract the JSON verdict; fail loudly on unparseable output."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in judge reply: {text[:200]!r}")
    obj = json.loads(match.group(0))
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in VERDICT_SCORE:
        raise ValueError(f"unknown verdict {verdict!r} in {text[:200]!r}")
    return verdict, str(obj.get("reason", "")).strip()


def judge_records(records, model, cache, cache_path,
                  sleep_s=1.5, limit=None, dry_run=False,
                  dataset=None, split=None, model_tag=None):
    """Judge open records; returns per-row verdict dicts.

    Closed records are skipped (strict exact match already decides
    them). In dry-run mode prompts are printed and nothing is called.
    dataset/split/model_tag fill in cache-entry provenance for
    records that do not carry them.
    """
    open_records = [(i, r) for i, r in enumerate(records, 1)
                    if str(r.get("answer_type", "")).strip().lower()
                    != "closed"]
    if limit:
        open_records = open_records[:limit]

    judged = []
    n_calls = 0
    for pos, (idx, rec) in enumerate(open_records, 1):
        prompt = build_prompt(rec)
        if dry_run:
            print(f"--- prompt {pos}/{len(open_records)} "
                  f"(row #{idx}) ---\n{prompt}\n")
            continue
        hit = lookup_cache(cache, model, rec, dataset, split, model_tag)
        if hit is not None:
            verdict, reason = hit
            source = "cache"
        else:
            if n_calls:
                time.sleep(sleep_s)
            text = call_with_backoff(prompt, model)
            verdict, reason = parse_verdict(text)
            store_cache(cache, model, rec, verdict, reason,
                        dataset, split, model_tag)
            save_cache(cache_path, cache)
            n_calls += 1
            source = "api"
        identity = _record_identity(rec, dataset, split, model_tag)
        row = {
            "idx": idx,
            "question": rec.get("question"),
            "gold": rec["gold"],
            "prediction": rec["prediction"],
            "category": rec.get("category"),
            "verdict": verdict,
            "reason": reason,
            "source": source,
        }
        if identity is not None:
            row.update({"dataset": identity[0], "split": identity[1],
                        "model_tag": identity[2],
                        "question_id": identity[3]})
        judged.append(row)
        print(f"[{pos}/{len(open_records)}] #{idx} {verdict} "
              f"({source}) gold={rec['gold']!r} "
              f"pred={rec['prediction']!r}", flush=True)
    if not dry_run:
        print(f"api calls this run: {n_calls} "
              f"(cache hits: {len(judged) - n_calls})")
    return judged


def agreement(judged, records):
    """Judge verdict vs strict / normalized exact-match verdicts."""
    by_idx = {i: r for i, r in enumerate(records, 1)}
    matrix = {"strict": {}, "normalized": {}}
    for row in judged:
        rec = by_idx[row["idx"]]
        strict_ok = strict.exact_match(rec["gold"], rec["prediction"]) == 1.0
        key = (row["verdict"], "correct" if strict_ok else "incorrect")
        matrix["strict"][key] = matrix["strict"].get(key, 0) + 1
        if normalize_medical is not None:
            norm_ok = strict.exact_match(
                normalize_medical.normalize_medical(rec["gold"]),
                normalize_medical.normalize_medical(
                    rec["prediction"])) == 1.0
            key = (row["verdict"], "correct" if norm_ok else "incorrect")
            matrix["normalized"][key] = \
                matrix["normalized"].get(key, 0) + 1
    return {track: {f"judge={j}, {track}={t}": n
                    for (j, t), n in sorted(cells.items())}
            for track, cells in matrix.items() if cells}


def summarize_judged(judged, records, model, n_bootstrap=2000):
    scores = [VERDICT_SCORE[r["verdict"]] for r in judged]
    strict_correct = [1.0 if r["verdict"] == "correct" else 0.0
                      for r in judged]
    counts = {v: sum(1 for r in judged if r["verdict"] == v)
              for v in VERDICT_SCORE}
    return {
        "judge_model": model,
        "rubric_version": RUBRIC_VERSION,
        "n_open_judged": len(judged),
        "verdict_counts": counts,
        "semantic_accuracy_partial_half": strict.summarize(
            scores, n_bootstrap),
        "semantic_accuracy_correct_only": strict.summarize(
            strict_correct, n_bootstrap),
        "agreement": agreement(judged, records),
    }


def format_judge_summary(result):
    lines = [
        f"judge model: {result['judge_model']} "
        f"(rubric {result['rubric_version']})",
        f"open questions judged: {result['n_open_judged']}",
        f"verdicts: {result['verdict_counts']}",
    ]
    for key, label in (
            ("semantic_accuracy_partial_half",
             "semantic accuracy (partial = 0.5)"),
            ("semantic_accuracy_correct_only",
             "semantic accuracy (correct only) ")):
        s = result[key]
        lines.append(f"{label}: {s['score']:.4f}  "
                     f"(95% CI {s['ci95'][0]:.4f}-{s['ci95'][1]:.4f}, "
                     f"n={s['n']})")
    for track, cells in result["agreement"].items():
        lines.append(f"agreement vs {track} exact match:")
        for cell, n in cells.items():
            lines.append(f"  {cell}: {n}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", help="predictions JSONL file")
    parser.add_argument("--model", default=MODEL_DEFAULT)
    parser.add_argument("--cache", default="judge_cache.json",
                        help="verdict cache file (default judge_cache.json)")
    parser.add_argument("--dataset",
                        help="dataset name for cache-entry provenance "
                             "(e.g. vqa_rad); record fields win")
    parser.add_argument("--split",
                        help="split name for cache-entry provenance "
                             "(e.g. test); record fields win")
    parser.add_argument("--model-tag",
                        help="tag of the evaluated model for "
                             "cache-entry provenance "
                             "(e.g. qwen25vl3b-lora); "
                             "record fields win")
    parser.add_argument("--sleep", type=float, default=1.5,
                        help="seconds between API calls (default 1.5)")
    parser.add_argument("--limit", type=int,
                        help="judge only the first N open questions")
    parser.add_argument("--dry-run", action="store_true",
                        help="print prompts, make no API calls")
    parser.add_argument("--out", help="write judge metrics JSON here")
    parser.add_argument("--judged-out",
                        help="write per-row verdicts JSONL here")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    records = strict.load_predictions(args.predictions)


    cache = load_cache(args.cache)
    judged = judge_records(records, args.model, cache,
                           args.cache, sleep_s=args.sleep,
                           limit=args.limit, dry_run=args.dry_run,
                           dataset=args.dataset, split=args.split,
                           model_tag=args.model_tag)
    if args.dry_run:
        print("dry run: no API calls made")
        return

    result = summarize_judged(judged, records, args.model, args.bootstrap)
    print()
    print(format_judge_summary(result))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\njudge metrics written to {args.out}")
    if args.judged_out:
        with open(args.judged_out, "w", encoding="utf-8") as f:
            for row in judged:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"per-row verdicts written to {args.judged_out}")


if __name__ == "__main__":
    main()
