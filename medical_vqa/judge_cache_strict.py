#!/usr/bin/env python3
"""Versioned prompt-fingerprint judge cache (schema v2).

Author: Qiao Huang

The original llm_judge cache keyed verdicts by
``named:<dataset>|<split>|<model_tag>|<question_id>`` -- no prompt
content -- and validated only judge model, rubric *version label*,
gold, and prediction. A changed question text, or changed rubric
text whose RUBRIC_VERSION was not bumped, therefore silently reused
a stale verdict (both reproduced 2026-12-31). Legacy entries lacking
gold/prediction also passed, because validation defaulted the
missing fields to the current record's values.

Schema v2 binds key and validity to a sha256 fingerprint of the
*entire rendered prompt* (rubric text + question + gold + prediction,
exactly as sent) plus the judge model, generation config, endpoint,
and rubric version label. Any change to any of those is a different
fingerprint, hence a miss. Entries without a v2 fingerprint --
including all 1,290 entries in the historical judge_cache.json,
which store no question and no prompt hash -- are preserved in the
cache file untouched but are **not reused**: they are unverifiable
under strict rules, and reusing them requires re-judging or an
explicit, documented reconstruction assumption. Historical judge
results computed from them are likewise preserved unchanged; this
module changes future cache reuse only.
"""

from __future__ import annotations

import hashlib
import json

CACHE_SCHEMA_VERSION = 2
VERDICTS = ("correct", "partially_correct", "incorrect")


def prompt_hash(prompt, model, generation_config=None, endpoint=None,
                rubric_version=None):
    """sha256 fingerprint of everything that determines a verdict."""
    payload = json.dumps(
        {"cache_schema": CACHE_SCHEMA_VERSION,
         "model": model,
         "endpoint": endpoint,
         "rubric_version": rubric_version,
         "generation_config": generation_config or {},
         "prompt": prompt},
        ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_key(prompt, model, generation_config=None, endpoint=None,
              rubric_version=None):
    return (f"v{CACHE_SCHEMA_VERSION}:prompt:"
            + prompt_hash(prompt, model, generation_config, endpoint,
                          rubric_version))


def make_entry(prompt, model, record, verdict, reason,
               generation_config=None, endpoint=None, rubric_version=None,
               identity=None):
    entry = {
        "verdict": verdict,
        "reason": reason,
        "model": model,
        "cache_schema": CACHE_SCHEMA_VERSION,
        "prompt_hash": prompt_hash(prompt, model, generation_config,
                                   endpoint, rubric_version),
        "generation_config": generation_config or {},
        "endpoint": endpoint,
        "rubric": rubric_version,
        "question": record.get("question"),
        "gold": record["gold"],
        "prediction": record["prediction"],
    }
    if identity:
        # dataset/split/model_tag/question_id: provenance only, never
        # part of the reuse decision.
        entry.update(identity)
    return entry


def store(cache, prompt, model, record, verdict, reason,
          generation_config=None, endpoint=None, rubric_version=None,
          identity=None):
    """Add a v2 entry; legacy entries in ``cache`` are left untouched."""
    key = cache_key(prompt, model, generation_config, endpoint,
                    rubric_version)
    cache[key] = make_entry(prompt, model, record, verdict, reason,
                            generation_config, endpoint, rubric_version,
                            identity)
    return key


def lookup(cache, prompt, model, record, generation_config=None,
           endpoint=None, rubric_version=None):
    """Return (verdict, reason) only on an exact fingerprint match.

    Rejects: missing entry, legacy entry without a v2 prompt_hash
    (even if planted under a v2 key), fingerprint mismatch (any
    rubric/question/gold/prediction/model/config/endpoint change),
    and entries whose stored question/gold/prediction disagree with
    the record (defense in depth against hand-edited caches).
    """
    entry = cache.get(cache_key(prompt, model, generation_config,
                                endpoint, rubric_version))
    if not isinstance(entry, dict):
        return None
    if entry.get("cache_schema") != CACHE_SCHEMA_VERSION:
        return None
    if entry.get("prompt_hash") != prompt_hash(
            prompt, model, generation_config, endpoint, rubric_version):
        return None
    if entry.get("model") != model:
        return None
    if entry.get("generation_config", {}) != (generation_config or {}):
        return None
    if entry.get("endpoint") != endpoint:
        return None
    if entry.get("rubric") != rubric_version:
        return None
    if entry.get("question") != record.get("question"):
        return None
    if entry.get("gold") != record["gold"] \
            or entry.get("prediction") != record["prediction"]:
        return None
    if entry.get("verdict") not in VERDICTS:
        return None
    return entry["verdict"], entry.get("reason", "")
