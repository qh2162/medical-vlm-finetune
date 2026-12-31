#!/usr/bin/env python3
"""Unit tests for the dual-track evaluation add-on.

Author: Qiao Huang

Run: python test_dual_track.py
Covers: synonym pairs that must flip to correct under normalization,
pairs that must NOT flip (left/right, distinct findings), closed
verdict stability, and judge prompt/verdict parsing. No API calls.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import llm_judge
import normalize_medical as nm
import score as strict

FAILURES = []


def check(name, condition, detail=""):
    status = "ok" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        FAILURES.append(name)


def norm_exact(gold, pred):
    return strict.exact_match(nm.normalize_medical(gold),
                              nm.normalize_medical(pred)) == 1.0


def norm_recall(gold, pred):
    return strict.token_recall(nm.normalize_medical(gold),
                               nm.normalize_medical(pred))


# --- Pairs that MUST flip to correct (observed lexical false negatives) ---
MUST_FLIP = [
    ("axial", "Transverse"),
    ("one", "1"),
    ("twelve", "12"),
    ("ct", "CT Scan"),
    ("adipose tissue", "Fat"),
    ("xr", "X-ray"),
    ("plain film xray", "X-ray"),
    ("plain film", "X-ray"),
    ("gallstones", "Bile stones"),
    ("appendicitis", "Acute Appendicitis"),
    ("nodular opacities", "Nodules"),
    ("posterioranterior", "PA"),
    ("ivc", "inferior vena cava"),
    ("csf", "cerebrospinal fluid"),
    ("t2 weighted", "T2-weighted"),
    ("mri", "MR"),
    ("large intestine", "colon"),
    ("small intestine", "small bowel"),
    ("enlarged heart", "cardiomegaly"),
    ("both sides", "bilateral"),
    ("coronal", "frontal"),
]
for gold, pred in MUST_FLIP:
    check(f"flip: {gold!r} == {pred!r}", norm_exact(gold, pred),
          f"normalized gold={nm.normalize_medical(gold)!r} "
          f"pred={nm.normalize_medical(pred)!r}")

# Partial-credit improvements (recall must rise, exact may stay 0).
check("recall: t2mri vs MRI = 0.5",
      norm_recall("t2mri", "MRI") == 0.5,
      f"got {norm_recall('t2mri', 'MRI')}")
check("recall: t2 weighted mri vs T2-weighted = 2/3",
      abs(norm_recall("t2 weighted mri", "T2-weighted") - 2 / 3) < 1e-9,
      f"got {norm_recall('t2 weighted mri', 'T2-weighted')}")
check("recall: mrflair vs MRI = 0.5",
      norm_recall("mrflair", "MRI") == 0.5)
check("recall: dwi diffusion weighted vs Diffusion-weighted imaging (DWI) = 1",
      norm_recall("dwi diffusion weighted",
                  "Diffusion-weighted imaging (DWI)") == 1.0)
check("recall: ringenhancing lesions vs ring enhancing lesions = 1",
      norm_recall("ringenhancing lesions", "ring enhancing lesions") == 1.0)

# --- Pairs that must NOT flip (true errors stay errors) ---
MUST_NOT_FLIP = [
    ("right", "Left"),
    ("right temporal lobe", "Left Temporal Lobe"),
    ("right lung", "Left"),
    ("upper left", "Right upper lobe"),
    ("pulmonary nodules", "Pleural Effusion"),
    ("bullous lesion", "Pleural effusion"),
    ("free air", "Right-sided pleural effusion"),
    ("cardiomegaly with pulmonary edema", "Pneumonia"),
    ("brain", "Central Nervous System"),
    ("chest", "Respiratory System"),
    ("ct with contrast", "CT Scan"),       # contrast info lost: no flip
    ("coronal", "PA"),
    ("axial", "coronal"),
    ("yes", "No"),
    ("no", "Yes"),
    ("34 cm", "1.5 cm"),
    ("two", "2 lesions"),                  # count alone is not the answer
]
for gold, pred in MUST_NOT_FLIP:
    check(f"no-flip: {gold!r} != {pred!r}", not norm_exact(gold, pred),
          f"normalized gold={nm.normalize_medical(gold)!r} "
          f"pred={nm.normalize_medical(pred)!r}")

check("recall stays 0: right temporal lobe vs Left hemisphere (partial only via lobe)",
      norm_recall("right temporal lobe", "Left hemisphere") == 0.0)

# --- Closed verdict stability on synthetic records ---
records = [
    {"gold": "yes", "prediction": "Yes", "answer_type": "closed",
     "question": "Is there a mass?"},
    {"gold": "no", "prediction": "Yes", "answer_type": "closed",
     "question": "Pneumoperitoneum?"},
    {"gold": "axial", "prediction": "Transverse", "answer_type": "open",
     "question": "What plane?"},
    {"gold": "right lung", "prediction": "Left", "answer_type": "open",
     "question": "Which lung is abnormal?"},
]
result = nm.dual_track(records, n_bootstrap=200)
check("closed verdicts unchanged", result["n_closed_verdict_changes"] == 0)
check("exactly one verdict change (axial)",
      result["n_verdict_changes"] == 1
      and result["verdict_changes"][0]["idx"] == 3)
check("strict overall < normalized overall",
      result["strict"]["overall"]["score"]
      < result["normalized"]["overall"]["score"])
check("rule attribution present",
      any("synonym" in r for r in
          result["verdict_changes"][0]["rules_prediction"]))

# --- Judge: prompt + verdict parsing (no API) ---
prompt = llm_judge.build_prompt(records[2])
check("judge prompt contains question/gold/prediction",
      "What plane?" in prompt and "axial" in prompt
      and "Transverse" in prompt)
check("judge rubric has left/right rule",
      "left/right flip is always incorrect" in prompt)
verdict, _ = llm_judge.parse_verdict(
    '{"verdict": "partially_correct", "reason": "broader category"}')
check("parse_verdict partially_correct", verdict == "partially_correct")
verdict, _ = llm_judge.parse_verdict(
    'Here is my grading: {"verdict": "correct", "reason": "synonym"}')
check("parse_verdict tolerates surrounding text", verdict == "correct")
try:
    llm_judge.parse_verdict("I think it is right")
    check("parse_verdict rejects non-JSON", False)
except ValueError:
    check("parse_verdict rejects non-JSON", True)

# --- Judge cache keys: named identity, invalidation, fallback ---
judge_model = llm_judge.MODEL_DEFAULT
named_rec = {"gold": "axial", "prediction": "Transverse",
             "answer_type": "open", "question": "What plane?",
             "dataset": "vqa_rad", "split": "test",
             "model_tag": "qwen25vl3b-lora", "id": 207}
check("named cache key format",
      llm_judge.cache_key(judge_model, named_rec)
      == "named:vqa_rad|test|qwen25vl3b-lora|207")
id_only_rec = dict(records[2], id=207)
check("CLI identity fills gaps for records carrying only an id",
      llm_judge.cache_key(judge_model, id_only_rec, dataset="vqa_rad",
                          split="test", model_tag="zero-shot")
      == "named:vqa_rad|test|zero-shot|207"
      and llm_judge.named_cache_key(id_only_rec) is None)

cache = {}
llm_judge.store_cache(cache, judge_model, named_rec, "correct",
                      "synonym")
entry = cache["named:vqa_rad|test|qwen25vl3b-lora|207"]
check("cache entry stores verdict/model/rubric/identity",
      entry["verdict"] == "correct" and entry["model"] == judge_model
      and entry["rubric"] == llm_judge.RUBRIC_VERSION
      and entry["dataset"] == "vqa_rad"
      and entry["question_id"] == "207")
# Same question in a later session: fresh cache dict loaded from disk
# contents, same record -> hit, no API call needed.
reloaded = dict(cache)
check("named key hits across sessions",
      llm_judge.lookup_cache(reloaded, judge_model, named_rec)
      == ("correct", "synonym"))
judged = llm_judge.judge_records([named_rec], judge_model, reloaded, None,
                                 sleep_s=0)
check("judge_records serves named hit from cache",
      judged[0]["source"] == "cache"
      and judged[0]["question_id"] == "207")

# Rubric bump or judge-model change must miss, not silently reuse.
saved_rubric = llm_judge.RUBRIC_VERSION
llm_judge.RUBRIC_VERSION = "v999-test"
check("rubric bump misses",
      llm_judge.lookup_cache(reloaded, judge_model, named_rec) is None)
llm_judge.RUBRIC_VERSION = saved_rubric
check("judge model change misses",
      llm_judge.lookup_cache(reloaded, "some-other-model", named_rec)
      is None)
changed = dict(named_rec, prediction="coronal")
check("changed prediction under same named key misses",
      llm_judge.lookup_cache(reloaded, judge_model, changed) is None)

# Fallback: no identity fields -> content hash, still reusable, and
# legacy hash-keyed entries hit even when identity is supplied later.
bare_rec = {"gold": "fat", "prediction": "adipose tissue",
            "answer_type": "open", "question": "What tissue?"}
bare_key = llm_judge.cache_key(judge_model, bare_rec)
check("fallback key is a content hash",
      len(bare_key) == 64 and not bare_key.startswith("named:"))
legacy_cache = {bare_key: {"verdict": "correct", "reason": "synonym",
                           "model": judge_model,
                           "rubric": llm_judge.RUBRIC_VERSION}}
check("fallback hash hits",
      llm_judge.lookup_cache(legacy_cache, judge_model, bare_rec)
      == ("correct", "synonym"))
check("legacy hash entry hits when identity supplied later",
      llm_judge.lookup_cache(legacy_cache, judge_model, bare_rec,
                             dataset="vqa_rad", split="test",
                             model_tag="zero-shot")
      == ("correct", "synonym"))

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES: {FAILURES}")
    sys.exit(1)
print("all tests passed")
