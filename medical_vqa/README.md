# Medical VQA LoRA: Qwen2.5-VL-3B on VQA-RAD and SLAKE

Author: Qiao Huang

Parameter-efficient adaptation of a small general-purpose vision-language
model to radiology visual question answering, with controlled ablations
and a failure taxonomy. The study asks which components of a 3B VLM
actually need to move for medical VQA — and reports the negative results
(format prompting, input resolution, cross-dataset transfer) with the
same care as the gains.

![SLAKE Color category: format prompting collapses it to 0.029, plain prompting scores 0.324-0.588 depending on resolution, archived B1 LoRA reaches 0.912](figures/fig1_slake_color.png)

![Left: validation eval_loss by epoch, B1 SLAKE frozen LoRA vs B4 VQA-RAD projector unfrozen (different datasets, compare shape not level). Right: Yes-gap widened by unfreezing](figures/fig2_overfit_yesgap.png)

![VQA-RAD 144-case open-error taxonomy before/after LoRA; finding priors 50 to 49, the unmoved class](figures/fig3_error_taxonomy.png)

Figures regenerate from measured values only: `python make_figures.py`
(PDF + PNG in `figures/`).

## Repository layout

```
REPORT.md               full write-up, provenance labels, cost ledger
RESULTS.md              B1 rerun / B2 filled results tables
ABLATION_PLAN.md        pre-registered contrasts, win bars, stop rules
convert_data.py         dataset conversion with source.jpg collision guard
eval_zeroshot.py        plain/format eval, --adapter, --image-max-pixels
score.py                strict lexical scoring + bootstrap CIs
normalize_medical.py    synonym-normalized re-scoring (dual track)
llm_judge.py            LLM-as-a-Judge, rubric v1, v2 fingerprint cache
judge_cache_strict.py   prompt-fingerprint cache; legacy entries not reused
strict_pairing.py       strict record pairing for paired comparisons
stats_compare.py        paired bootstrap / McNemar / Yes-gap verdict
archive_results.py      archive predictions+metrics+ledger+adapter, sha256
make_figures.py         figures/ from measured values
configs/                training + single-variable ablation YAMLs
results/                aggregate result JSONs (no per-item records)
figures/                figure PDFs/PNGs from measured values
tests/                  conversion + dual-track tests
closeout/               GRPO (C1) + ROI probe closeout, aggregate results
```

## Archive provenance

Run archives (predictions, metrics, cost ledger, adapter) were
tarred with sha256 printed at run end. A read-only audit on
2026-12-28 found that all six Kaggle Quick Save versions show
**0 output files**: Quick Save persisted the notebook and its cell
outputs, but did not capture the tar artifacts. So the summaries,
metrics, and sha256 values below are persisted in cell outputs and
this repository, while the tar files themselves (predictions /
adapter file bodies) were not persisted and are lost with their
sessions. B1 was instead retrained and B2 run on cloud GPU on
2026-12-30; their prediction files are verified locally and the
full output archives remain in private archive storage. No weights or archives are in
this repository.

| Archive | Size at run end | sha256 (printed at run end) | Status |
|---|---|---|---|
| B0 resolution probe | 48,515 B | `406c156feea00c683e78cca07938cccf66003d95cfd9f78dd7a0d1d21e2a9589` | summary/sha256 persisted; tar not persisted via Quick Save |
| B1 SLAKE frozen LoRA | 110,926,655 B | `2e20b7ab548b7cb09e12f4581658147fe0065e9e8c2d846e0c5cc69f974b5100` | summary/sha256 persisted; tar not persisted — superseded by cloud GPU rerun below |
| B1 rerun / B2 (cloud GPU, 2026-12-30) | predictions 1,061 lines each | B1 `54397034...a390`, B2 `c5f9641e...319f` (predictions) | predictions verified locally; full archives in private archive storage, adapter sha256 not collected |
| B4 VQA-RAD projector unfrozen | 251,160,288 B | `3a7161a91a8739ab1425c4581f5ac1941d141ab58d89845be26c38682d34308e` | summary/sha256 persisted; tar not persisted via Quick Save |
| VQA-RAD main LoRA | — | — | adapter/predictions lost with ephemeral session; archived cell outputs only |

## Results

Greedy decoding, fp16, plain prompt. Fine-tuned runs and the B2/B1
rerun used `image_max_pixels: 589824`; the zero-shot rows below and
the archived VQA-RAD LoRA row were evaluated at processor-default
resolution. Locked-resolution (589824) zero-shot aggregates are
SLAKE overall 0.577 and VQA-RAD overall 0.555 (REPORT.md Section
4.4). Closed = exact-match accuracy; open = token recall
(LLaVA-Med protocol).

| Run | Closed | Open recall | Overall | n |
|---|---|---|---|---|
| VQA-RAD zero-shot | 0.739 | 0.299 | 0.564 | 451 |
| VQA-RAD LoRA (frozen vision) | 0.798 | 0.384 | 0.634 | 451 |
| SLAKE zero-shot | 0.697 | 0.512 | 0.585 | 1061 |
| SLAKE LoRA (frozen vision) | 0.858 | 0.819 | 0.834 | 1061 |
| SLAKE adapter -> VQA-RAD (cross-eval) | 0.724 | 0.207 | 0.519 | 451 |
| VQA-RAD LoRA + projector unfrozen (B4) | 0.776 | 0.365 | 0.613 | 451 |
| SLAKE LoRA frozen, rerun (B1, cloud GPU) | 0.853 | 0.822 | 0.834 | 1061 |
| SLAKE LoRA + projector unfrozen (B2) | 0.868 | 0.833 | 0.847 | 1061 |

- SLAKE LoRA vs zero-shot: an observed aggregate difference of
  **+25.7 overall points** at matched locked resolution (0.834 vs
  0.577; no paired CI is retained for this contrast, and the test
  set was reused during development — see Limitations). Closed
  accuracy 0.858 is numerically close to the published
  LLaVA-Med 7B number (0.853) at less than half the model size
  (different protocol/selection history; not an established
  equivalence);
  open recall 0.819 vs LLaVA-Med 0.831.
- VQA-RAD LoRA: +7.0 overall points; closed 0.798 vs LLaVA-Med 0.842.
- Format-constrained prompting: neutral on VQA-RAD (0.564 -> 0.563),
  harmful on SLAKE (0.585 -> 0.541; Color category 0.324 -> 0.029).
  Plain prompting is used for every fine-tuned run.
- Resolution probe (zero-shot, SLAKE): 262144 / 589824 / 1048576
  image pixels -> overall 0.568 / 0.577 / 0.581, CIs overlapping.
  Resolution is not the bottleneck; 589824 is locked.
- Cross-dataset transfer degrades (-3.6 points vs the locked-resolution
  VQA-RAD zero-shot anchor: 0.519 vs 0.555): single-dataset LoRA
  learns that dataset's answer distribution.
- Projector unfreezing on VQA-RAD (B4, single variable vs the main
  run): overall 0.613, below the frozen LoRA 0.634 (archived,
  processor-default resolution) and below the pre-registered win
  bar; Yes-gap widened (+0.052 -> +0.087) and validation eval_loss
  rose every epoch (0.815 -> 0.892 -> 1.031). At 1,608 training QA,
  36.7M unfrozen projector parameters overfit the answer
  distribution instead of moving finding priors. Vision-tower
  unfreezing is cut on this evidence.
- Projector unfreezing on SLAKE (B2, single variable vs the B1
  cloud GPU rerun, whose overall matched the archived B1 overall
  at 0.8340 — category-level values differed, so this is overall
  agreement, not exact reproduction): overall 0.8466 vs 0.8340,
  paired delta
  +0.0126 [95% CI -0.0019, +0.0280], McNemar p=0.3269 — below
  the pre-registered +2-point bar with CI including 0, verdict
  **NO WIN**. But no B4 harm signal appeared: Yes-gap -0.011
  (B4: +0.087), Color 1.000, nearly every category
  small-positive. At 4,918 QA no harm signal appeared, but the
  gain does not clear the bar. The data-scale explanation for
  the B4/B2 contrast is a hypothesis, not an established
  mechanism: dataset, training-set size, and task mix differ.
  Frozen LoRA remains the recommended recipe at this scale.
- Dual-track re-scoring of the cloud GPU runs: synonym
  normalization flips exactly zero verdicts on both B1 and B2
  (overall delta +0.0000). Semantic-judge scoring
  (gemini-3.5-flash-lite, rubric v1, 645 open per run) completed
  2026-12-31: B1 0.8047, B2 0.8194 (partial = 0.5), paired diff
  +0.0147 with 95% CI including 0 — consistent with the NO WIN
  verdict; strict lexical remains the headline.
- Evaluation-reliability audit (2026-12-31): strict pairing of the
  actual B1/B2 prediction files succeeds for all 1,061 rows (ids,
  question, gold, answer_type, category match), so the paired
  delta/CI/McNemar and the **NO WIN** verdict are unchanged. Image
  identity is unverifiable from those files (they carry no image
  field; all 1,061 pairs are `image_unverified`) and rests on both
  runs having consumed the same test JSONL. `stats_compare.py` now
  pairs strictly by default and `eval_zeroshot.py` carries the image
  path and identity fields into new prediction files.

Error taxonomy (144 locked VQA-RAD open errors, before -> after LoRA):
lexical false negatives 12 -> 9, left/right confusion 43 -> 36,
finding priors 50 -> 49, small-lesion misses 35 -> 31, noisy gold
4 -> 4. LoRA learned answer distribution and part of the side
convention; finding priors barely moved. The projector-unfreeze ablation
targeting them failed on VQA-RAD (B4, above); the SLAKE version
(B2, above) was the data-scale control and is a NO WIN with no
harm signal (see `ABLATION_PLAN.md` for the pre-registration).

Full write-up with provenance labels: `REPORT.md`. Taxonomy detail: REPORT.md Section 4.7
(aggregate counts only; per-item examples are not redistributed).

Follow-up arms (2026-12-31, see [`closeout/`](closeout/README.md)):
GRPO from B1 (C1, beta=0) scored 0.8334 vs B1 0.8340, paired 95% CI
[-0.0089, +0.0073] — NO WIN for the evaluated step-20 checkpoint;
training stopped prematurely at step 21/80 on a zero-variance batch
(grad_norm 0.0), so the full 80-step protocol was not fairly tested.
A 50-question validation ROI crop probe was unfavorable (full image
0.8333, random crop 0.6800, predicted ROI crop 0.5400, fallback
1/50); parse success is not localization accuracy and no
localization claim is made. Both lines are deferred; B1 remains the
recommended configuration and the supplementary judge track is
unchanged.

## Method

- Base: `Qwen/Qwen2.5-VL-3B-Instruct`; LLaMA-Factory SFT + LoRA
  (rank 16, alpha 32, dropout 0.05, all LM linear layers), vision
  tower and multimodal projector frozen in the main runs.
- lr 1e-4 cosine, warmup 0.03, 3 epochs, effective batch 16
  (per-device 1 x accumulation 16 on a 16GB T4; 4x4 and 2x8 both
  CUDA-OOM — the 2x8 failure was deterministic at an epoch-boundary
  batch in cross_entropy), fp16, cutoff_len 1024.
- Official splits only, as converted in-job. VQA-RAD train pool
  1,797 QA (1,608 train + 189 image-grouped validation carve-out),
  test 451. SLAKE English: train 4,918 QA / 450 images, val
  1,053 / 96, test 1,061 / 96 (distinct-image counts asserted
  in-job; conversion report and image lists were not retained, so
  image-level split integrity is unverified — see Limitations).
- Eval: closed exact match, open token recall + exact match,
  open/closed/overall separately, bootstrap 95% CIs, per-category
  breakdown, Yes-gap (predicted-yes vs gold yes rate). Dual-track
  re-scoring (synonym normalization, LLM-as-a-Judge) is implemented
  in `normalize_medical.py` / `llm_judge.py`; strict lexical remains
  the headline metric.

### Data-pipeline guard worth copying

Every SLAKE image is named `source.jpg`, distinguished only by folder
(`imgs/xmlabNNN/source.jpg`). Indexing images by basename collapses
the whole dataset onto one image — silently. `convert_data.py`
indexes by full relative path, aborts on ambiguous references and
flattening collisions, and asserts distinct-image counts per split
(450 / 96 / 96). Regression tests: `tests/test_convert_data.py`. If your
conversion report ever prints images=1, stop.

## Reproduce

```bash
# 1. Convert datasets to ShareGPT format + test JSONL
#    (VQA-RAD from OSF https://osf.io/89kps/ ; SLAKE from
#     https://www.med-vqa.com/slake/ , English subset)
python convert_data.py --dataset vqa_rad --raw <raw_dir> --out data/
python convert_data.py --dataset slake   --raw <raw_dir> --out data/
# check the conversion report: SLAKE distinct images 450/96/96

# 2. Zero-shot baselines (plain + format)
python eval_zeroshot.py --test data/slake_test.jsonl --mode plain \
    --dtype fp16 --image-max-pixels 589824 --tag slake_zeroshot
python eval_zeroshot.py --test data/slake_test.jsonl --mode format \
    --dtype fp16 --image-max-pixels 589824 --tag slake_zeroshot

# 3. Train (LLaMA-Factory; register datasets in data/dataset_info.json)
llamafactory-cli train configs/train_slake_b1.yaml
llamafactory-cli train configs/train_vqa_rad.yaml

# 4. Evaluate the adapter (resolution must match training)
python eval_zeroshot.py --test data/slake_test.jsonl --mode plain \
    --dtype fp16 --image-max-pixels 589824 \
    --adapter saves/qwen25vl3b/lora/slake --tag slake_lora

# 5. Archive immediately (predictions, metrics, cost ledger, adapter)
python archive_results.py --results-dir results \
    --out results_archive.tar.gz \
    --include-adapter saves/qwen25vl3b/lora/slake
```

Dependency pins that matter (LLaMA-Factory caps): transformers
>=4.49,<=4.57; peft <=0.20.0; trl <=0.24.0; datasets <=4.0.0.
On T4, uninstall torchao if peft's integration check fails.
`template: qwen2_vl` is correct for Qwen2.5-VL in LLaMA-Factory.

Staged ablation configs are the projector-unfrozen variants in
`configs/` (SLAKE B2 and VQA-RAD B4); each changes one variable
against its frozen control. Decision rules are pre-registered in
`ABLATION_PLAN.md`. Other registered contrasts (vision unfrozen,
rank, lr, resolution tiers) were not run and have no config here.

## Limitations

- **Repeated test-set access / post-selection scores.** The SLAKE
  test set received at least nine full evaluations and VQA-RAD at
  least seven during development; prompt choice, resolution lock,
  category guardrails, arm cuts, and the frozen-recipe
  recommendation were informed by test results. Reported scores
  (including B1 0.8340) are therefore post-selection observed
  differences, not pristine held-out estimates, and no untouched
  confirmatory test remains in this study. Checkpoint selection
  for GRPO used validation only. The B2 and GRPO **NO WIN**
  verdicts are preserved unchanged; clustering/reuse caveats only
  widen uncertainty around differences whose CIs already include 0.
- **Image-level split integrity unverified.** No raw data,
  converted splits, conversion report, or image identifiers were
  retained with the prediction files, so SLAKE image overlap,
  exact cross-split duplicates, and near-duplicates (adjacent
  slices/patients) cannot be verified from retained artifacts.
  Official splits and in-job distinct-image counts (450/96/96) are
  consistent with image-disjoint splits but do not prove it;
  image-disjoint would still not imply patient-disjoint. The
  converter has no cross-split overlap guard. Bootstrap CIs are
  question-level; image-clustered CIs cannot be computed from
  retained artifacts (predictions carry no image field) and would
  be wider (1,061 questions on 96 images). No clustered interval
  is reported rather than fabricating one.
- VQA-RAD's official split is question-level: images appear in both
  train and test. Numbers are reported for comparability with
  published work; an image-disjoint split would be stricter.
- Qwen2.5-VL pretraining may include VQA-RAD/SLAKE material;
  contamination cannot be ruled out and zero-shot strength should
  be read with that caveat.
- Small test sets (VQA-RAD n=451, SLAKE Color n=34): differences
  inside bootstrap CIs are reported as no difference.
- Single seed, fp16. VQA-RAD LoRA numbers are archived run outputs
  (adapter/predictions lost with an ephemeral session — see
  `REPORT.md` provenance section). B0/B1/B4 summaries and printed
  sha256 are persisted, but their tar artifacts were not captured
  by Kaggle Quick Save (2026-12-28 audit: 0 output files in all
  six versions). B1/B2 were rerun/run on cloud GPU on
  2026-12-30 with prediction files verified locally; full
  archives remain in private archive storage and adapter sha256 / trainer eval_loss
  were not collected locally. Normalized dual-track delta is
  exactly +0.0000 on both runs; judge scoring completed
  2026-12-31 (B1 0.8047, B2 0.8194, paired CI includes 0).
- Judge track: a single judge model, no human-adjudicated
  validation sample, and exact-input dedupe reuse (identical
  question/gold/prediction share one verdict; see RESULTS.md).
  Judge verdicts are stochastic across calls, so reuse is a
  protocol choice, stated wherever judge numbers appear.
  Judge results are supplementary and never replace strict.
  Cache reliability (2026-12-31 audit): the original cache key
  contained no prompt content, so a changed question or rubric text
  could silently reuse a stale verdict. The cache is now schema v2
  (sha256 fingerprint of the full rendered prompt + judge model +
  generation config + endpoint + rubric version; any change
  misses). The 1,290 historical cache entries store no question or
  prompt hash, so they are unverifiable under v2 rules: they are
  preserved untouched but not reused, and judge results already
  computed from them are preserved unchanged. Reuse requires
  re-judging or an explicit documented reconstruction assumption.
- Token recall (open answers) has no precision term and is
  monotone in answer length, hence gameable: a constant 50-token
  shotgun answer scores SLAKE open recall 0.831 (B1 0.822, B2
  0.833) with exact match 0.000. Partial credit is lexical, not
  semantic (laterality flip "lower right lung" -> "lower left
  lung" = 0.667; dropped negation = 0.5), recall 1.0 is not
  correctness, and overall mixes binary closed exact match with
  partial open recall (B1 open recall 0.8216 vs open exact
  0.7581). The metric is unchanged for comparability; read recall
  as a lenient upper bound alongside open exact match and mean
  answer length, and do not compare recall across systems with
  different verbosity. Details in `score.py`.
- Benchmark adaptation study only; not a clinical tool.

## Data licenses

- VQA-RAD: distributed via OSF (https://osf.io/89kps/) under CC0;
  underlying images are MedPix-sourced — check the source terms
  before redistributing images.
- SLAKE: via https://www.med-vqa.com/slake/ . The official page
  states no explicit standard license (some mirrors tag CC BY 4.0);
  conservatively, do not redistribute the dataset — download it
  from the authors and cite Liu et al. (ISBI 2021).
- Base model `Qwen/Qwen2.5-VL-3B-Instruct` is released under the
  Qwen Research License Agreement (non-commercial use only), not
  Apache-2.0. No base weights or adapters are included here; any
  future adapter release must comply with that license.
- This directory contains code, configs, figures, and aggregate
  result summaries only — no dataset images, QA pairs, per-item
  predictions, or model weights.
