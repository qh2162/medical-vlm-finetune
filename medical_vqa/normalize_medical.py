#!/usr/bin/env python3
"""Medical synonym normalization and dual-track re-scoring for VQA.

Author: Qiao Huang

The strict lexical track (score.py, LLaVA-Med protocol) is the headline,
comparable metric and is NOT modified here. This module adds a second,
normalized track that removes purely lexical false negatives -- synonyms,
abbreviations, number words vs digits, hyphenation, and concatenated
gold-answer forms that occur in VQA-RAD (e.g. gold "t2mri", "mrflair") --
so the gap between the two tracks measures how much of the apparent
error is metric artifact rather than model error.

Design rules for the synonym table:
  - Only true equivalences. No left/right merging, no finding merging
    (pleural effusion is never normalized toward pulmonary nodules),
    no broader/narrower category collapsing (brain != central nervous
    system). Granularity differences are left to the LLM judge.
  - Every group is explicit and listed below; there is no fuzzy or
    edit-distance matching anywhere in this file.
  - Ambiguous abbreviations are documented where they occur (PA/AP).

Usage:
    python normalize_medical.py predictions.jsonl
    python normalize_medical.py predictions.jsonl --out dual_metrics.json \
        --diff verdict_changes.json
"""

import argparse
import json
import os
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score as strict  # noqa: E402  (strict track, unmodified)

# ---------------------------------------------------------------------------
# Synonym / equivalence groups: canonical form -> equivalent variants.
# Variants are written in natural form; they are run through the same
# base normalization as answers before matching, so "x-ray" and "xray"
# below are the same entry after hyphen handling. Multi-word variants
# match as phrases, longest first.
# ---------------------------------------------------------------------------
SYNONYM_GROUPS = {
    # Imaging planes / projections. Note: "pa"/"ap" are ambiguous in
    # general (pulmonary artery / anteroposterior); in short VQA answers
    # to orientation questions they denote the projection. Documented
    # here so the choice is auditable.
    "axial": ["transverse", "axial plane", "transverse plane"],
    "coronal": ["frontal", "coronal plane", "frontal plane"],
    "sagittal": ["sagittal plane"],
    "posterioranterior": ["posteroanterior", "pa", "pa view",
                          "posterior anterior", "postero anterior"],
    "anteroposterior": ["ap", "ap view", "anterior posterior",
                        "antero posterior"],
    "supine": ["lying supine"],
    "prone": ["lying prone"],
    # Modalities
    "xray": ["x ray", "xr", "plain film", "plain film xray",
             "plain radiograph", "radiograph", "radiography",
             "plain xray", "xray film"],
    "ct": ["ct scan", "computed tomography", "cat scan",
           "computed axial tomography"],
    "mri": ["mr", "magnetic resonance imaging", "mri scan", "mr scan",
            "magnetic resonance"],
    "ultrasound": ["sonography", "sonogram", "ultrasonography"],
    "mammogram": ["mammography"],
    "angiogram": ["angiography"],
    "pet": ["positron emission tomography", "pet scan"],
    "flair": ["fluid attenuated inversion recovery"],
    "dwi": ["diffusion weighted imaging", "diffusion weighted"],
    # Anatomy / structures
    "fat": ["adipose tissue", "adipose"],
    "ivc": ["inferior vena cava"],
    "svc": ["superior vena cava"],
    "csf": ["cerebrospinal fluid"],
    "aca": ["anterior cerebral artery"],
    "mca": ["middle cerebral artery"],
    "pca": ["posterior cerebral artery"],
    "bowel": ["intestine", "intestines"],
    "colon": ["large intestine", "large bowel"],
    "esophagus": ["oesophagus"],
    "bilateral": ["both sides", "bilaterally"],
    # Findings / conditions (true synonyms only)
    "gallstones": ["gallstone", "bile stones", "bile stone",
                   "cholelithiasis"],
    "kidney stones": ["kidney stone", "nephrolithiasis", "renal calculi",
                      "renal calculus"],
    "appendicitis": ["acute appendicitis"],
    "nodules": ["nodule", "nodular opacities", "nodular opacity"],
    "cardiomegaly": ["enlarged heart", "cardiac enlargement",
                     "heart enlargement"],
    "hepatomegaly": ["enlarged liver", "liver enlargement"],
    "splenomegaly": ["enlarged spleen", "spleen enlargement"],
    "tumor": ["tumour", "tumors", "tumours"],
    "edema": ["oedema"],
    "hemorrhage": ["haemorrhage", "hemorrhages"],
    "ischemia": ["ischaemia"],
    "normal": ["unremarkable"],
    "notseen": ["not seen", "not visible", "not visualized",
                "not visualised"],
    # Morphological variants (plural / derived forms of the same word)
    "enlarged": ["enlargement"],
    "dilated": ["dilatation", "dilation"],
    "obstruction": ["obstructed"],
    "fracture": ["fractures", "fractured"],
    "opacity": ["opacities"],
    "abnormality": ["abnormalities"],
    "lesion": ["lesions"],
    "cyst": ["cysts"],
    "effusion": ["effusions"],
    "consolidation": ["consolidations"],
    "ventricle": ["ventricles"],
    "artery": ["arteries"],
    "vein": ["veins"],
    "lobe": ["lobes"],
    "rib": ["ribs"],
    "stone": ["stones"],
    "calcification": ["calcifications"],
    "mass": ["masses"],
    "hemisphere": ["hemispheres"],
    "sinus": ["sinuses"],
    "kidney": ["kidneys"],
    "lung": ["lungs"],
}

# Concatenated gold-answer forms seen in VQA-RAD (single token, no space
# or hyphen in the reference answer). Explicit map only -- no fuzzy
# splitting of unknown tokens.
CONCATENATED_FORMS = {
    "t2mri": "t2 mri",
    "t1mri": "t1 mri",
    "mrflair": "mri flair",
    "t2weighted": "t2 weighted",
    "t1weighted": "t1 weighted",
    "pulmonarylymphatic": "pulmonary lymphatic",
    "ringenhancing": "ring enhancing",
    "airfluid": "air fluid",
    "hyperattenuating": "hyper attenuating",
    "hypoattenuating": "hypo attenuating",
}

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}


def _base_tokens(text):
    """Lowercase, split hyphens/slashes, strip punctuation and articles.

    Mirrors score.normalize except hyphens become token boundaries
    ("t2-weighted" -> ["t2", "weighted"]) instead of joining tokens,
    which is the single largest source of lexical false negatives.
    """
    if text is None:
        return []
    text = str(text).strip().lower()
    text = text.replace("-", " ").replace("/", " ")
    text = text.translate(str.maketrans("", "", string.punctuation))
    return [t for t in text.split() if t not in strict.ARTICLES]


def _build_phrase_map():
    """variant token tuple -> canonical string, longest variants first."""
    phrase_map = {}
    for canonical, variants in SYNONYM_GROUPS.items():
        canon = " ".join(_base_tokens(canonical))
        phrase_map[tuple(_base_tokens(canonical))] = canon
        for variant in variants:
            phrase_map[tuple(_base_tokens(variant))] = canon
    return phrase_map


_PHRASE_MAP = _build_phrase_map()
_MAX_PHRASE_LEN = max(len(k) for k in _PHRASE_MAP)


def normalize_medical(text, return_rules=False):
    """Normalize an answer for the normalized track.

    Returns the normalized string, or (string, [rules fired]) when
    return_rules is True. Rules are recorded so every verdict change
    in the diff list can be attributed to a specific table entry.
    """
    rules = []
    raw = "" if text is None else str(text)
    if "-" in raw:
        rules.append("hyphen_split")

    tokens = _base_tokens(raw)

    # Concatenated gold forms (explicit map, token level).
    expanded = []
    for tok in tokens:
        if tok in CONCATENATED_FORMS:
            rules.append(f"concatenated:{tok}")
            expanded.extend(CONCATENATED_FORMS[tok].split())
        else:
            expanded.append(tok)
    tokens = expanded

    # Number words -> digits.
    numbered = []
    for tok in tokens:
        if tok in NUMBER_WORDS:
            rules.append(f"number_word:{tok}")
            numbered.append(NUMBER_WORDS[tok])
        else:
            numbered.append(tok)
    tokens = numbered

    # Synonym phrases, longest match first, left to right.
    out = []
    i = 0
    while i < len(tokens):
        matched = None
        for length in range(min(_MAX_PHRASE_LEN, len(tokens) - i), 0, -1):
            key = tuple(tokens[i:i + length])
            if key in _PHRASE_MAP:
                matched = (length, _PHRASE_MAP[key])
                break
        if matched:
            length, canon = matched
            original = " ".join(tokens[i:i + length])
            if original != canon:
                rules.append(f"synonym:{original}->{canon}")
            out.extend(canon.split())
            i += length
        else:
            out.append(tokens[i])
            i += 1

    normalized = " ".join(out)
    # Preserve score.py yes/no unification for whole-answer matches.
    if normalized in strict.YES_VARIANTS:
        normalized = "yes"
    elif normalized in strict.NO_VARIANTS:
        normalized = "no"

    if return_rules:
        return normalized, rules
    return normalized


def normalized_records(records):
    """Copy of records with gold/prediction medically normalized.

    Scoring the copy with score.score_records reuses the exact strict
    metric definitions (closed exact match, open token recall, overall,
    bootstrap CIs) on normalized text, so the two tracks differ only
    in normalization, never in metric definition.
    """
    out = []
    for rec in records:
        copy = dict(rec)
        copy["gold"] = normalize_medical(rec["gold"])
        copy["prediction"] = normalize_medical(rec["prediction"])
        out.append(copy)
    return out


def verdict_changes(records):
    """Rows whose primary score changes under normalization, with rules."""
    changes = []
    for idx, rec in enumerate(records, 1):
        strict_score = strict.primary_score(rec)
        norm_gold, gold_rules = normalize_medical(rec["gold"], True)
        norm_pred, pred_rules = normalize_medical(rec["prediction"], True)
        norm_rec = dict(rec, gold=norm_gold, prediction=norm_pred)
        norm_score = strict.primary_score(norm_rec)
        if norm_score != strict_score:
            changes.append({
                "idx": idx,
                "answer_type": rec.get("answer_type"),
                "category": rec.get("category"),
                "question": rec.get("question"),
                "gold": rec["gold"],
                "prediction": rec["prediction"],
                "normalized_gold": norm_gold,
                "normalized_prediction": norm_pred,
                "strict_score": round(strict_score, 4),
                "normalized_score": round(norm_score, 4),
                "rules_gold": gold_rules,
                "rules_prediction": pred_rules,
            })
    return changes


def dual_track(records, n_bootstrap=2000):
    """Strict + normalized metrics and the verdict-change diff."""
    strict_metrics = strict.score_records(records, n_bootstrap)
    norm_metrics = strict.score_records(
        normalized_records(records), n_bootstrap)
    changes = verdict_changes(records)
    closed_changes = [c for c in changes
                      if str(c["answer_type"]).strip().lower() == "closed"]
    return {
        "strict": strict_metrics,
        "normalized": norm_metrics,
        "n_verdict_changes": len(changes),
        "n_closed_verdict_changes": len(closed_changes),
        "verdict_changes": changes,
    }


def format_dual(result):
    lines = ["=== Strict lexical track (score.py, headline) ===",
             strict.format_summary(result["strict"]),
             "",
             "=== Normalized track (medical synonyms) ===",
             strict.format_summary(result["normalized"]),
             "",
             "=== Delta (normalized - strict) ==="]
    for key, label in (("closed_accuracy", "closed accuracy "),
                       ("open_recall", "open recall     "),
                       ("open_exact_match", "open exact match"),
                       ("overall", "overall         ")):
        s, n = result["strict"][key], result["normalized"][key]
        if s["score"] is None or n["score"] is None:
            lines.append(f"{label}: n/a")
        else:
            lines.append(f"{label}: {n['score'] - s['score']:+.4f}  "
                         f"({s['score']:.4f} -> {n['score']:.4f})")
    lines.append(
        f"verdict changes: {result['n_verdict_changes']} rows "
        f"({result['n_closed_verdict_changes']} closed)")
    if result["n_closed_verdict_changes"]:
        lines.append("WARNING: closed verdicts changed under "
                     "normalization; inspect the diff list.")
    lines.append("")
    lines.append("=== Verdict changes (idx | type | gold -> pred | "
                 "strict -> normalized | rules) ===")
    for c in result["verdict_changes"]:
        rules = sorted(set(c["rules_gold"] + c["rules_prediction"]))
        lines.append(
            f"#{c['idx']} | {c['answer_type']} | "
            f"{c['gold']!r} -> {c['prediction']!r} | "
            f"{c['strict_score']:.3f} -> {c['normalized_score']:.3f} | "
            f"{', '.join(rules)}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", help="predictions JSONL file")
    parser.add_argument("--out", help="write dual-track metrics JSON here")
    parser.add_argument("--diff",
                        help="write verdict-change diff JSON here")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="bootstrap resamples (default 2000)")
    args = parser.parse_args()

    records = strict.load_predictions(args.predictions)
    result = dual_track(records, args.bootstrap)
    print(format_dual(result))

    if args.out:
        metrics = {k: result[k] for k in
                   ("strict", "normalized", "n_verdict_changes",
                    "n_closed_verdict_changes")}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"\ndual-track metrics written to {args.out}")
    if args.diff:
        with open(args.diff, "w", encoding="utf-8") as f:
            json.dump(result["verdict_changes"], f, indent=2)
        print(f"verdict-change diff written to {args.diff}")


if __name__ == "__main__":
    main()
