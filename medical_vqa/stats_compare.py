#!/usr/bin/env python3
"""Paired statistical comparison of two prediction files.

Author: Qiao Huang

Compares a candidate run against a baseline run on the same test set
(e.g. B2 SLAKE projector-unfrozen vs B1 frozen control) and prints
the pre-registered verdict in one command:

    python stats_compare.py baseline_predictions.jsonl \
        candidate_predictions.jsonl --dataset slake

Tests: paired bootstrap CI on the overall primary-score difference
(closed exact match / open token recall, as in score.py), exact
McNemar test on closed-question correctness, Yes-gap for each run
with a bootstrap CI, and per-category deltas with the Color
guardrail. Win bars are pre-registered in ABLATION_PLAN.md:
SLAKE overall +2 points, VQA-RAD +3 points, paired CI excluding 0,
Color >= 0.20.

Records are paired strictly (strict_pairing.py): a stable
question_id/id is required, ids must be unique and identical as sets,
and question text, answer_type, exact gold, category/dataset/split,
and image identity (when present) must match per id. Positional
pairing is refused unless --allow-positional is passed (field checks
still apply). Prediction files written before 2026-12-31 carry no
image field; those pairs are flagged image_unverified in the verdict
(--require-image rejects them instead). Strict pairing of the
published SLAKE B1/B2 files succeeds for all 1061 rows (ids,
question, gold, answer_type, category match; image unverified), so
the published delta/CI/McNemar and the NO WIN verdict are unchanged.
"""

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import exact_match, load_predictions, normalize, primary_score  # noqa: E402
from strict_pairing import PairingError, strict_pair  # noqa: E402


def pair_records_with_meta(base, cand, *, require_image=False,
                           allow_positional=False):
    """Strictly pair records; exit with the pairing error if invalid."""
    try:
        return strict_pair(base, cand, require_image=require_image,
                           allow_positional=allow_positional)
    except PairingError as exc:
        sys.exit(f"strict pairing failed: {exc}")


def pair_records(base, cand, *, require_image=False,
                 allow_positional=False):
    """Strictly paired (baseline, candidate) record tuples."""
    return [(b, c) for b, c, _meta in pair_records_with_meta(
        base, cand, require_image=require_image,
        allow_positional=allow_positional)]


def paired_bootstrap_ci(diffs, n_resamples=2000, seed=42):
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_resamples):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (means[int(0.025 * n_resamples)],
            means[min(n_resamples - 1, int(0.975 * n_resamples))])


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def yes_gap(records):
    """Predicted-yes rate minus gold yes rate on closed yes/no rows."""
    rows = [r for r in records
            if str(r.get("answer_type", "")).lower() == "closed"
            and normalize(r["gold"]) in ("yes", "no")]
    if not rows:
        return None, 0
    pred_yes = sum(normalize(r["prediction"]) == "yes" for r in rows) / len(rows)
    gold_yes = sum(normalize(r["gold"]) == "yes" for r in rows) / len(rows)
    return pred_yes - gold_yes, len(rows)


def yes_gap_ci(records, n_resamples=2000, seed=42):
    rows = [r for r in records
            if str(r.get("answer_type", "")).lower() == "closed"
            and normalize(r["gold"]) in ("yes", "no")]
    if len(rows) < 2:
        return (None, None)
    rng = random.Random(seed)
    gaps = []
    for _ in range(n_resamples):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        gaps.append(yes_gap(sample)[0])
    gaps.sort()
    return (gaps[int(0.025 * n_resamples)],
            gaps[min(n_resamples - 1, int(0.975 * n_resamples))])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", help="baseline predictions JSONL")
    parser.add_argument("candidate", help="candidate predictions JSONL")
    parser.add_argument("--dataset", choices=("slake", "vqa_rad"),
                        default="slake", help="sets the win bar (default slake)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--require-image", action="store_true",
                        help="reject pairs whose image identity is "
                             "absent from both files (default: flag "
                             "them image_unverified)")
    parser.add_argument("--allow-positional", action="store_true",
                        help="allow row-order pairing when ids are "
                             "absent (all field checks still apply)")
    parser.add_argument("--out", help="also write the verdict JSON here")
    args = parser.parse_args()

    win_bar = 0.02 if args.dataset == "slake" else 0.03
    base = load_predictions(args.baseline)
    cand = load_predictions(args.candidate)
    paired = pair_records_with_meta(
        base, cand, require_image=args.require_image,
        allow_positional=args.allow_positional)
    pairs = [(b, c) for b, c, _meta in paired]
    n_image_unverified = sum(1 for _b, _c, meta in paired
                             if meta["image_unverified"])
    n = len(pairs)

    base_scores = [primary_score(r) for r, _ in pairs]
    cand_scores = [primary_score(r) for _, r in pairs]
    diffs = [c - b for b, c in zip(base_scores, cand_scores, strict=True)]
    delta = sum(diffs) / n
    ci = paired_bootstrap_ci(diffs, args.bootstrap)

    closed_pairs = [(b, c) for b, c in pairs
                    if str(b.get("answer_type", "")).lower() == "closed"]
    b_only = sum(1 for b, c in closed_pairs
                 if exact_match(b["gold"], b["prediction"]) == 1
                 and exact_match(c["gold"], c["prediction"]) == 0)
    c_only = sum(1 for b, c in closed_pairs
                 if exact_match(b["gold"], b["prediction"]) == 0
                 and exact_match(c["gold"], c["prediction"]) == 1)
    p_value = mcnemar_exact(b_only, c_only)

    base_gap, gap_n = yes_gap([b for b, _ in pairs])
    cand_gap, _ = yes_gap([c for _, c in pairs])
    cand_gap_ci = yes_gap_ci([c for _, c in pairs], args.bootstrap)

    by_cat = defaultdict(lambda: ([], []))
    for (b, _c), bs, cs in zip(pairs, base_scores, cand_scores,
                               strict=True):
        cat = str(b.get("category") or "uncategorized")
        by_cat[cat][0].append(bs)
        by_cat[cat][1].append(cs)
    categories = {}
    for cat, (bs, cs) in sorted(by_cat.items()):
        categories[cat] = {
            "n": len(bs),
            "baseline": round(sum(bs) / len(bs), 4),
            "candidate": round(sum(cs) / len(cs), 4),
            "delta": round(sum(cs) / len(cs) - sum(bs) / len(bs), 4),
        }
    # Case-insensitive: a lowercase "color" category must not let the
    # guardrail pass silently. On SLAKE the category must exist
    # (n=34); if it is absent the guardrail cannot be verified and
    # the verdict is NO WIN. VQA-RAD has no Color category (n/a).
    color = next((s for cat, s in categories.items()
                  if cat.strip().lower() == "color"), None)
    if color is not None:
        color_ok = color["candidate"] >= 0.20
    else:
        color_ok = args.dataset != "slake"

    win = delta >= win_bar and ci[0] > 0 and color_ok
    verdict = {
        "dataset": args.dataset, "n": n,
        "pairing": {"strict": True,
                    "image_unverified": n_image_unverified,
                    "require_image": args.require_image,
                    "allow_positional": args.allow_positional},
        "baseline_overall": round(sum(base_scores) / n, 4),
        "candidate_overall": round(sum(cand_scores) / n, 4),
        "delta": round(delta, 4),
        "delta_ci95": [round(ci[0], 4), round(ci[1], 4)],
        "win_bar": win_bar,
        "mcnemar_closed": {"baseline_only_correct": b_only,
                           "candidate_only_correct": c_only,
                           "p_exact": round(p_value, 6), "n_closed": len(closed_pairs)},
        "yes_gap": {"baseline": None if base_gap is None else round(base_gap, 4),
                    "candidate": None if cand_gap is None else round(cand_gap, 4),
                    "candidate_ci95": [None if v is None else round(v, 4)
                                       for v in cand_gap_ci],
                    "n_yesno": gap_n},
        "categories": categories,
        "color_guardrail_ok": color_ok,
        "verdict": "WIN" if win else "NO WIN",
    }

    print(f"n = {n} paired questions ({args.dataset}, win bar +{win_bar:.0%})")
    if n_image_unverified:
        print(f"warning: image identity unverified for "
              f"{n_image_unverified}/{n} pairs (no image field in "
              f"either prediction file)")
    print(f"overall: baseline {verdict['baseline_overall']:.4f} -> "
          f"candidate {verdict['candidate_overall']:.4f}  "
          f"delta {delta:+.4f}  paired 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    print(f"McNemar (closed, n={len(closed_pairs)}): baseline-only {b_only}, "
          f"candidate-only {c_only}, exact p = {p_value:.4g}")
    if base_gap is not None:
        print(f"Yes-gap: baseline {base_gap:+.4f} -> candidate {cand_gap:+.4f} "
              f"(95% CI [{cand_gap_ci[0]:+.4f}, {cand_gap_ci[1]:+.4f}], n={gap_n})")
    print("categories (baseline -> candidate, delta):")
    for cat, s in categories.items():
        print(f"  {cat:<20s} n={s['n']:<5d} {s['baseline']:.4f} -> "
              f"{s['candidate']:.4f}  ({s['delta']:+.4f})")
    if color is None and args.dataset == "slake":
        print("Color guardrail (>=0.20): FAILED "
              "(no Color category in baseline file; cannot verify)")
    elif color is None:
        print("Color guardrail (>=0.20): n/a (no Color category)")
    else:
        print(f"Color guardrail (>=0.20): "
              f"{'ok' if color_ok else 'FAILED'}")
    print(f"VERDICT: {verdict['verdict']} "
          f"(delta {delta:+.4f} vs bar +{win_bar:.2f}, CI "
          f"{'excludes' if ci[0] > 0 else 'includes'} 0)")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(verdict, f, indent=2)
        print(f"verdict written to {args.out}")


if __name__ == "__main__":
    main()
