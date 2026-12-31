#!/usr/bin/env python3
"""Standalone scorer for medical VQA predictions.

Author: Qiao Huang

Reads a predictions JSONL file (one JSON object per line) and recomputes
all metrics with bootstrap 95% confidence intervals, so inference and
scoring stay decoupled. Works for zero-shot runs, LoRA runs, or any other
system that emits the same format.

Expected fields per line:
    gold        reference answer (string)
    prediction  model answer (string)
    answer_type "closed" or "open" (case-insensitive; CLOSED/OPEN ok)
    category    optional question category for the breakdown

Metrics (LLaVA-Med protocol):
    closed  exact-match accuracy after normalization
    open    token recall against the gold answer, plus exact match
    overall mean of the per-question primary score (closed: exact match,
            open: token recall), matching how published overall numbers
            combine the two

Token-recall limitations (measured 2026-12-31; the metric is kept
unchanged for comparability, but read it as a lenient upper bound):
  * No precision term, so recall is monotone in answer length and
    gameable: adding tokens can never lower it. A constant 50-token
    "shotgun" answer (the 50 most frequent gold tokens, identical for
    every question) scores SLAKE open recall 0.831 -- above B1's
    0.822, essentially B2's 0.833 -- with exact match 0.000. The
    short-phrase prompt and short observed answers (mean ~1.6 tokens)
    keep this latent in the reported runs, but recall is not
    comparable across systems/prompts with different verbosity.
  * Partial credit is lexical, not semantic: "lower right lung" ->
    "lower left lung" scores 0.667 despite the laterality flip, and
    "no pneumothorax" -> "pneumothorax" scores 0.5 despite the dropped
    negation; correct paraphrases can score low ("left and top" ->
    "upper left" = 0.333). Recall 1.0 is not correctness (extra or
    reordered tokens are free: "lung" -> "lung heart" = 1.0).
  * Normalization deletes punctuation rather than spacing it
    ("2.5" -> "25", hyphenated terms fuse); articles are dropped but
    "and" is retained.
  * Overall mixes closed exact match (binary) with open token recall
    (partial), inflating it relative to an all-exact number (B1 open
    recall 0.8216 vs open exact 0.7581). Always report open exact
    match and mean answer length alongside recall; the judge track is
    the semantic estimate, exact match the floor.

Usage:
    python score.py predictions.jsonl
    python score.py predictions.jsonl --out results.json --bootstrap 2000
"""

import argparse
import json
import random
import string
import sys
from collections import Counter, defaultdict

ARTICLES = {"a", "an", "the"}
YES_VARIANTS = {"yes", "yeah", "yep", "true", "present"}
NO_VARIANTS = {"no", "nope", "false", "absent", "none"}


def normalize(text):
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


def token_recall(gold, prediction):
    """Fraction of gold tokens present in the prediction (multiset).

    Lenient and length-gameable (no precision term); see the module
    docstring for measured limitations before comparing systems.
    """
    gold_tokens = normalize(gold).split()
    if not gold_tokens:
        return 0.0
    pred_counter = Counter(normalize(prediction).split())
    hits = 0
    for tok in gold_tokens:
        if pred_counter.get(tok, 0) > 0:
            hits += 1
            pred_counter[tok] -= 1
    return hits / len(gold_tokens)


def exact_match(gold, prediction):
    return 1.0 if normalize(gold) == normalize(prediction) else 0.0


def primary_score(record):
    """Per-question primary score: closed exact match, open token recall."""
    if str(record.get("answer_type", "")).strip().lower() == "closed":
        return exact_match(record["gold"], record["prediction"])
    return token_recall(record["gold"], record["prediction"])


def bootstrap_ci(scores, n_resamples=2000, seed=42):
    """Percentile bootstrap 95% CI for the mean of per-question scores."""
    if not scores:
        return (0.0, 0.0)
    if len(scores) == 1:
        return (scores[0], scores[0])
    rng = random.Random(seed)
    n = len(scores)
    means = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += scores[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return (lo, hi)


def summarize(scores, n_bootstrap=2000):
    if not scores:
        return {"n": 0, "score": None, "ci95": None}
    lo, hi = bootstrap_ci(scores, n_bootstrap)
    return {
        "n": len(scores),
        "score": round(sum(scores) / len(scores), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
    }


def score_records(records, n_bootstrap=2000):
    closed, opened, overall = [], [], []
    open_exact = []
    by_category = defaultdict(list)
    answer_lengths = []
    for rec in records:
        atype = str(rec.get("answer_type", "")).strip().lower()
        score = primary_score(rec)
        overall.append(score)
        if atype == "closed":
            closed.append(score)
        else:
            opened.append(score)
            open_exact.append(exact_match(rec["gold"], rec["prediction"]))
        category = rec.get("category")
        if category:
            by_category[str(category)].append(score)
        answer_lengths.append(len(normalize(rec["prediction"]).split()))

    result = {
        "n_total": len(records),
        "closed_accuracy": summarize(closed, n_bootstrap),
        "open_recall": summarize(opened, n_bootstrap),
        "open_exact_match": summarize(open_exact, n_bootstrap),
        "overall": summarize(overall, n_bootstrap),
        "mean_answer_length_tokens": (
            round(sum(answer_lengths) / len(answer_lengths), 2)
            if answer_lengths else None
        ),
    }
    if by_category:
        result["by_category"] = {
            cat: summarize(scores, n_bootstrap)
            for cat, scores in sorted(by_category.items())
        }
    return result


def load_predictions(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.exit(f"{path}:{lineno}: invalid JSON ({exc})")
            for field in ("gold", "prediction", "answer_type"):
                if field not in rec:
                    sys.exit(
                        f"{path}:{lineno}: missing field '{field}'. "
                        f"Fields found: {sorted(rec.keys())}"
                    )
            records.append(rec)
    if not records:
        sys.exit(f"{path}: no prediction records found")
    return records


def format_summary(result):
    lines = [f"n = {result['n_total']}"]
    for key, label in (
        ("closed_accuracy", "closed accuracy "),
        ("open_recall", "open recall     "),
        ("open_exact_match", "open exact match"),
        ("overall", "overall         "),
    ):
        s = result[key]
        if s["n"] == 0:
            lines.append(f"{label}: n/a (no questions)")
        else:
            lines.append(
                f"{label}: {s['score']:.4f}  "
                f"(95% CI {s['ci95'][0]:.4f}-{s['ci95'][1]:.4f}, n={s['n']})"
            )
    lines.append(
        f"mean answer length: {result['mean_answer_length_tokens']} tokens"
    )
    if "by_category" in result:
        lines.append("by category (primary score):")
        for cat, s in result["by_category"].items():
            lines.append(
                f"  {cat:<20s} {s['score']:.4f}  "
                f"(95% CI {s['ci95'][0]:.4f}-{s['ci95'][1]:.4f}, n={s['n']})"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", help="predictions JSONL file")
    parser.add_argument("--out", help="also write metrics JSON to this path")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="bootstrap resamples (default 2000)")
    args = parser.parse_args()

    records = load_predictions(args.predictions)
    result = score_records(records, args.bootstrap)
    print(format_summary(result))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nmetrics written to {args.out}")


if __name__ == "__main__":
    main()
