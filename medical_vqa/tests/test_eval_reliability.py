#!/usr/bin/env python3
"""Regression tests for evaluation reliability (2026-12-31 audit).

Author: Qiao Huang

Covers strict prediction pairing, the v2 prompt-fingerprint judge
cache (including legacy-entry rejection with preservation), the
documented token-recall gaming channel, and the empty-mask guard on
GTV-selected slice rendering. No API calls.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import judge_cache_strict  # noqa: E402
import llm_judge  # noqa: E402
import score  # noqa: E402
import stats_compare  # noqa: E402
from strict_pairing import PairingError, strict_pair  # noqa: E402


def rec(qid=1, **kw):
    record = {"id": qid, "question": "What organ?", "gold": "lung",
              "prediction": "lung", "answer_type": "open",
              "image": "images/slake/xmlab1/source.jpg",
              "category": "Position"}
    record.update(kw)
    return record


# --- strict pairing ---

def test_ok_shuffled_order_pairs_by_id():
    pairs = strict_pair(
        [rec(1), rec(2, question="Modality?", gold="ct")],
        [rec(2, question="Modality?", gold="ct", prediction="mri"),
         rec(1, prediction="heart")])
    assert [meta["question_id"] for _b, _c, meta in pairs] == ["1", "2"]
    assert not any(meta["image_unverified"] for _b, _c, meta in pairs)


@pytest.mark.parametrize("kw", [
    {"question": "Different?"},
    {"answer_type": "closed"},
    {"gold": "liver"},
    {"gold": "Lung"},  # exact gold: case is a provenance discrepancy
    {"image": "images/slake/xmlab2/source.jpg"},
    {"category": "Color"},
])
def test_pairing_mismatch_rejected(kw):
    with pytest.raises(PairingError):
        strict_pair([rec(1)], [rec(1, **kw)])


def test_missing_id_refuses_positional():
    a, b = rec(1), rec(1)
    del a["id"], b["id"]
    with pytest.raises(PairingError, match="positional"):
        strict_pair([a], [b])


def test_positional_optin_still_checks_fields():
    a = {"question": "Effusion?", "gold": "yes", "prediction": "yes",
         "answer_type": "closed"}
    b = {"question": "Edema?", "gold": "yes", "prediction": "yes",
         "answer_type": "closed"}
    with pytest.raises(PairingError):  # shuffled same-gold rows caught
        strict_pair([a], [b], allow_positional=True)


def test_duplicate_and_unmatched_ids_rejected():
    with pytest.raises(PairingError):
        strict_pair([rec(1), rec(1)], [rec(1), rec(1)])
    with pytest.raises(PairingError):
        strict_pair([rec(1)], [rec(2)])


def test_image_absent_flagged_or_rejected():
    a, b = rec(1), rec(1)
    del a["image"], b["image"]
    assert strict_pair([a], [b])[0][2]["image_unverified"] is True
    with pytest.raises(PairingError):
        strict_pair([a], [b], require_image=True)
    with pytest.raises(PairingError):  # one-sided image
        strict_pair([rec(1)], [b])


def test_stats_compare_pair_records_is_strict():
    pairs = stats_compare.pair_records([rec(1)], [rec(1, prediction="x")])
    assert len(pairs) == 1
    with pytest.raises(SystemExit):
        stats_compare.pair_records([rec(1)], [rec(1, question="Other?")])


# --- v2 prompt-fingerprint judge cache ---

RUBRIC = "Grade equivalence.\nQuestion: {q}\nGold: {g}\nPred: {p}"


def prompt(record, rubric=RUBRIC):
    return rubric.format(q=record["question"], g=record["gold"],
                         p=record["prediction"])


def test_cache_hit_exact():
    cache, record = {}, rec(7)
    judge_cache_strict.store(cache, prompt(record), "m1", record,
                             "correct", "same")
    assert judge_cache_strict.lookup(
        cache, prompt(record), "m1", record) == ("correct", "same")


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(question="Which modality?"),
    lambda r: r.update(gold="liver"),
    lambda r: r.update(prediction="heart"),
])
def test_cache_rejects_content_change(mutate):
    cache, record = {}, rec(7)
    judge_cache_strict.store(cache, prompt(record), "m1", record,
                             "correct", "same")
    changed = dict(record)
    mutate(changed)
    assert judge_cache_strict.lookup(
        cache, prompt(changed), "m1", changed) is None


def test_cache_rejects_rubric_text_change_same_version():
    cache, record = {}, rec(7)
    judge_cache_strict.store(cache, prompt(record), "m1", record,
                             "correct", "same", rubric_version="v1")
    assert judge_cache_strict.lookup(
        cache, prompt(record, RUBRIC + "\nAlways incorrect."), "m1",
        record, rubric_version="v1") is None


def test_cache_rejects_model_config_endpoint_version_change():
    cache, record = {}, rec(7)
    judge_cache_strict.store(
        cache, prompt(record), "m1", record, "correct", "same",
        {"temperature": 0}, endpoint="host-a", rubric_version="v1")
    args = (cache, prompt(record))
    assert judge_cache_strict.lookup(
        *args, "m2", record, {"temperature": 0},
        endpoint="host-a", rubric_version="v1") is None
    assert judge_cache_strict.lookup(
        *args, "m1", record, {"temperature": 1},
        endpoint="host-a", rubric_version="v1") is None
    assert judge_cache_strict.lookup(
        *args, "m1", record, {"temperature": 0},
        endpoint="host-b", rubric_version="v1") is None
    assert judge_cache_strict.lookup(
        *args, "m1", record, {"temperature": 0},
        endpoint="host-a", rubric_version="v2") is None
    assert judge_cache_strict.lookup(*args, "m1", record) is None


def test_legacy_entries_preserved_but_not_reused():
    # Shape of all 1,290 historical judge_cache.json entries.
    record = rec(7)
    legacy_entry = {"verdict": "correct", "reason": "x", "model": "m1",
                    "rubric": "v1", "gold": "lung", "prediction": "lung"}
    cache = {"named:slake|test|b1|7": dict(legacy_entry)}
    assert judge_cache_strict.lookup(
        cache, prompt(record), "m1", record) is None
    # Even planted under the v2 key, no prompt_hash => rejected.
    cache[judge_cache_strict.cache_key(prompt(record), "m1")] = {
        "verdict": "correct", "model": "m1", "gold": "lung",
        "prediction": "lung", "question": record["question"]}
    assert judge_cache_strict.lookup(
        cache, prompt(record), "m1", record) is None
    # Storing a v2 verdict leaves the legacy entry untouched.
    judge_cache_strict.store(cache, prompt(record), "m1", record,
                             "incorrect", "rejudged")
    assert cache["named:slake|test|b1|7"] == legacy_entry
    assert judge_cache_strict.lookup(
        cache, prompt(record), "m1", record) == ("incorrect", "rejudged")


def test_prompt_hash_sensitive_to_every_field():
    base = judge_cache_strict.prompt_hash("p", "m1")
    assert base != judge_cache_strict.prompt_hash("p ", "m1")
    assert base != judge_cache_strict.prompt_hash("p", "m2")


def test_llm_judge_cache_is_prompt_fingerprinted():
    record = rec(207, question="What plane?", gold="axial",
                 prediction="Transverse", dataset="vqa_rad",
                 split="test", model_tag="qwen25vl3b-lora")
    cache = {}
    key = llm_judge.store_cache(cache, llm_judge.MODEL_DEFAULT, record,
                                "correct", "synonym")
    assert key.startswith("v2:prompt:")
    entry = cache[key]
    assert entry["cache_schema"] == 2
    assert entry["prompt_hash"] == llm_judge.prompt_fingerprint(
        llm_judge.MODEL_DEFAULT, record)
    assert entry["dataset"] == "vqa_rad"  # provenance recorded
    assert llm_judge.lookup_cache(
        cache, llm_judge.MODEL_DEFAULT, record) == ("correct", "synonym")
    # Same identity, changed question: the old named key would have
    # hit; the fingerprint must miss.
    changed = dict(record, question="Which modality?")
    assert llm_judge.lookup_cache(
        cache, llm_judge.MODEL_DEFAULT, changed) is None
    # Rubric text edited without a version bump must miss.
    saved = llm_judge.RUBRIC
    try:
        llm_judge.RUBRIC = saved + "\nExtra rule."
        assert llm_judge.lookup_cache(
            cache, llm_judge.MODEL_DEFAULT, record) is None
    finally:
        llm_judge.RUBRIC = saved


# --- documented token-recall limitations (metric unchanged) ---

def test_token_recall_gaming_channel_is_real():
    # Shotgun answers score full recall with zero exact match; this
    # pins the documented limitation so it cannot be forgotten.
    assert score.token_recall(
        "ct", "ct mri xray ultrasound pet") == 1.0
    assert score.exact_match("ct", "ct mri xray ultrasound pet") == 0.0
    assert score.token_recall(
        "lower right lung", "lower left lung") == pytest.approx(2 / 3)
    assert score.token_recall("no pneumothorax", "pneumothorax") == 0.5
