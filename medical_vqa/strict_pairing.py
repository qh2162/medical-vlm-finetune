#!/usr/bin/env python3
"""Strict prediction pairing for paired VQA comparisons.

Author: Qiao Huang

Replaces the original stats_compare pairing, which fell back to
positional (row-order) pairing when ids were absent and checked only
normalized gold -- not question text, answer_type, category, or image
identity. Same-id records with different questions/types/images, and
shuffled same-gold rows, therefore paired silently. Gold equality is
a weak identity check here: in the SLAKE B1 file 749/1061 rows share
a (question, gold, answer_type) triple with another row.

Strict rules (default): every record must carry a stable id
(question_id or id); ids must be unique per file and identical as
sets across files; for each id, question text, answer_type, gold,
and (when present on both sides) category/dataset/split must match
(question: whitespace-collapsed; answer_type: case-insensitive;
gold: exact string, so ``Lung`` vs ``lung`` fails as a provenance
discrepancy). Image identity: if either side carries an image field,
both must, and the normalized relative paths must be equal (SLAKE
identity is the full relative path -- every file is ``source.jpg``).
If neither side carries one, pairing proceeds but the pair is
flagged ``image_unverified`` (prediction files written before
2026-12-31 drop the image field); pass ``require_image=True`` to
reject instead. Positional pairing is refused unless
``allow_positional=True``, and even then all field checks apply.
"""

from __future__ import annotations

IMAGE_FIELDS = ("image", "image_name", "image_path", "img_name", "image_id")


class PairingError(ValueError):
    """Two prediction files cannot be paired record-for-record."""


def _qid(rec):
    for field in ("question_id", "id"):
        if rec.get(field) is not None:
            return str(rec[field])
    return None


def _image(rec):
    for field in IMAGE_FIELDS:
        if rec.get(field):
            return str(rec[field]).replace("\\", "/").strip().lstrip("./")
    return None


def _norm_q(question):
    return " ".join(str(question).split())


def _check_pair(qid, a, b, require_image):
    problems = []
    if not a.get("question") or not b.get("question"):
        problems.append("question text missing on one/both sides")
    elif _norm_q(a["question"]) != _norm_q(b["question"]):
        problems.append(
            f"question {a['question']!r} != {b['question']!r}")
    if str(a.get("answer_type", "")).strip().lower() != \
            str(b.get("answer_type", "")).strip().lower():
        problems.append(
            f"answer_type {a.get('answer_type')!r} "
            f"!= {b.get('answer_type')!r}")
    if a.get("gold") != b.get("gold"):
        problems.append(f"gold {a.get('gold')!r} != {b.get('gold')!r}")
    for field in ("category", "dataset", "split"):
        if a.get(field) is not None and b.get(field) is not None \
                and a[field] != b[field]:
            problems.append(f"{field} {a[field]!r} != {b[field]!r}")
    image_a, image_b = _image(a), _image(b)
    image_unverified = image_a is None and image_b is None
    if (image_a is None) != (image_b is None):
        problems.append(
            f"image present on one side only ({image_a!r} vs {image_b!r})")
    elif image_a is not None and image_a != image_b:
        problems.append(f"image {image_a!r} != {image_b!r}")
    elif image_unverified and require_image:
        problems.append("image identity absent on both sides (require_image)")
    if problems:
        raise PairingError(f"pair {qid}: " + "; ".join(problems))
    return image_unverified


def strict_pair(base, cand, *, require_image=False, allow_positional=False):
    """Pair baseline/candidate records strictly, or raise PairingError.

    Returns a list of ``(base_rec, cand_rec, meta)`` in baseline file
    order, where meta is ``{"question_id": str,
    "image_unverified": bool}``.
    """
    def index(records, side):
        out = {}
        for i, rec in enumerate(records):
            qid = _qid(rec)
            if qid is None:
                if not allow_positional:
                    raise PairingError(
                        f"{side} record {i} has no question_id/id; "
                        "positional pairing refused (allow_positional=True "
                        "to override, field checks still apply)")
                qid = f"row{i}"
            if qid in out:
                raise PairingError(f"duplicate question_id in {side}: {qid}")
            out[qid] = rec
        return out

    base_idx = index(base, "baseline")
    cand_idx = index(cand, "candidate")
    if set(base_idx) != set(cand_idx):
        raise PairingError(
            f"id sets differ: baseline-only "
            f"{sorted(set(base_idx) - set(cand_idx))[:5]} candidate-only "
            f"{sorted(set(cand_idx) - set(base_idx))[:5]} "
            f"(n_base={len(base_idx)}, n_cand={len(cand_idx)})")
    pairs = []
    for i, rec in enumerate(base):
        qid = _qid(rec)
        if qid is None:
            qid = f"row{i}"
        unverified = _check_pair(qid, rec, cand_idx[qid], require_image)
        pairs.append((rec, cand_idx[qid],
                      {"question_id": qid,
                       "image_unverified": unverified}))
    return pairs
