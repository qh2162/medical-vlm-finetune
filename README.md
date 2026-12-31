# Medical VLM Adaptation on a CPU Budget: Calibration, Frozen Encoders, and Partial Fine-Tuning

[![CI](https://github.com/qh2162/medical-vlm-finetune/actions/workflows/ci.yml/badge.svg)](https://github.com/qh2162/medical-vlm-finetune/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Author: Qiao Huang ([qh2162](https://github.com/qh2162))

Companion to [medical-vlm-eval](https://github.com/qh2162/medical-vlm-eval),
[oncology-agent](https://github.com/qh2162/oncology-agent), and
[procova-simulation](https://github.com/qh2162/procova-simulation).
The evaluation study found that a general-purpose vision-language model
(Gemini 3.5 Flash-Lite) ranks NSCLC tumor volume well (Spearman
rho = 0.85, n = 40) but underestimates it systematically (median
estimate 0.54x the measured volume, only 58% within 2x). This project
asks the follow-up question: **how much adaptation fixes that, and what
adaptation is even possible without a GPU?**

**Headline: the cheapest adaptation wins. A one-parameter calibration
layer on the VLM's own outputs removes most of the bias (median ratio
0.54 -> 1.00, MAE log10 0.32 -> 0.22, leave-one-out). Training on a
frozen DINOv2 encoder over all 422 patients has median ratio near 1
(0.90 contour / 0.85 raw; median-only, not a full calibration
assessment) but ranks worse than the VLM from a single slice (rho 0.67-0.70); adding
deterministic contour measurements — counting the pixels of the red
contour that was already in the VLM's input image — scores better
than the VLM on every metric in the same-40 comparison (rho 0.92
vs 0.85, MAE log10 0.17 vs 0.32, 80% vs 58% within 2x; note the
contour method uses the expert contour as input, which the VLM
only saw rendered in the image). Partial
fine-tuning of the encoder's last block on CPU underperforms freezing
it. Measurement beats intuition, and calibration beats fine-tuning at
this scale.**

**Scope.** The NSCLC study above is not full multimodal VLM
fine-tuning: it adapts a vision encoder (frozen DINOv2 heads, an
attention adapter, and last-block partial fine-tuning) plus a
calibration layer on VLM outputs. The `medical_vqa/` study below
does fine-tune a VLM with LoRA on GPU.

**Two studies, different reproduction levels — do not merge their
numbers.**

| Study | Task / data | Model | Hardware | Reproducible from this repo? |
|---|---|---|---|---|
| A. NSCLC encoder adaptation | Tumor-volume estimation, NSCLC-Radiomics n=422 (calibration subset n=40) | Frozen DINOv2-S heads, contour geometry, last-block partial FT; calibration of Gemini zero-shot outputs | CPU (4 cores) | Smoke check from committed predictions; full pipeline needs TCIA download + two companion files |
| B. Medical VQA LoRA (`medical_vqa/`) | SLAKE/VQA-RAD question answering (SLAKE test 1,061 QA / 96 images) | Qwen2.5-VL-3B LoRA (B1/B2), GRPO C1, ROI probe | GPU (cloud) | No — code/configs/aggregate results only; no weights, per-item predictions, or datasets here |

Study B accuracy numbers are not comparable to Study A volume
metrics (Spearman rho, MAE log10). CI covers Study A core tests and
the smoke reproduction only; it does not install PyTorch, render
DICOM, or run Study B training/evaluation.

**Second study — Medical VQA LoRA (`medical_vqa/`).**
Parameter-efficient LoRA adaptation of Qwen2.5-VL-3B-Instruct on
VQA-RAD and SLAKE with pre-registered ablations. SLAKE
frozen-vision LoRA reaches overall 0.834 (+25.7 points over the
locked-resolution zero-shot aggregate 0.577; aggregate difference,
no paired CI retained; a rerun reproduced 0.8340 exactly).
Unfreezing the
multimodal projector (B2) scores 0.8466, paired delta +0.0126
[95% CI -0.0019, +0.0280] — below the pre-registered +2-point
bar, verdict NO WIN, with none of the overfitting harm seen at
VQA-RAD scale (B4); the data-scale explanation is a hypothesis,
not an established mechanism. See
[`medical_vqa/README.md`](medical_vqa/README.md) and
[`medical_vqa/REPORT.md`](medical_vqa/REPORT.md). Aggregate
results only; no per-item predictions or weights. The SLAKE test
set was evaluated repeatedly during development (at least nine
full evaluations; prompt, resolution, and recipe decisions were
informed by test results), so B1 0.8340 is a post-selection
observed score, not a pristine held-out estimate; image-level
split integrity is unverified from retained artifacts (see
`medical_vqa/README.md` Limitations).

## Contents

- [Installation](#installation)
- [Quickstart](#quickstart)
- [Feasibility first](#feasibility-first)
- [Methods](#methods)
- [Results](#results)
- [Limitations](#limitations)
- [Data availability, ethics, and intended use](#data-availability-ethics-and-intended-use)
- [Reproducibility](#reproducibility)
- [Repository structure](#repository-structure)
- [Related projects](#related-projects)
- [Citation](#citation)
- [License](#license)
- [Medical VQA LoRA study](medical_vqa/README.md)

## Installation

Requires Python 3.11 or newer. The core install (pinned versions in
[`requirements.txt`](requirements.txt)) covers the tests, calibration,
regression heads, figures, and the smoke reproduction — no PyTorch and
no DICOM data needed:

```bash
git clone https://github.com/qh2162/medical-vlm-finetune.git
cd medical-vlm-finetune
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For the full pipeline (DICOM rendering, DINOv2 embedding extraction,
partial fine-tuning), install the full requirements instead, which add
PyTorch, pydicom, and scikit-image:

```bash
pip install -r requirements-full.txt
# CPU-only PyTorch wheel (Study A needs no GPU; Study B in
# medical_vqa/ was run on GPU and is not rerun by this install):
# pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
```

Development tooling (pytest, ruff) is pinned in
[`requirements-dev.txt`](requirements-dev.txt); see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Quickstart

Verify the reported results from the committed per-patient predictions
— no downloads, runs in seconds:

```bash
pip install -r requirements.txt -r requirements-dev.txt
python scripts/reproduce.py   # recomputes every metric, regenerates figures
pytest -q                     # unit + committed-results consistency tests
```

Expected output ends with `Smoke reproduction passed` and the headline
table (contour geometry rho 0.88, MAE log10 0.18; VLM median ratio
0.54 -> 1.00 after one-parameter calibration).

## Feasibility first

Hardware for Study A (the original design constraint): 4 throttled
CPU cores, ~8 GB RAM, no GPU. Four routes were assessed before
building (details in
[`docs/feasibility.md`](docs/feasibility.md)):

| Route | Verdict |
|---|---|
| LoRA fine-tune a small open VLM (2B) | Infeasible: weights alone ~4 GB bf16; CPU throughput orders of magnitude too low. One training step through a single DINOv2-S block (22M model) takes 2.7 s here. Needs a GPU (>=16 GB was the pre-run estimate; the later
`medical_vqa/` LoRA study ran on cloud GPU). |
| Fine-tune via Gemini API | Not available: no tunable model in the Gemini API / AI Studio since May 2025; tuning is enterprise-Cloud only, no free tier. |
| Calibration layer on VLM outputs | Done (below). |
| Train heads / adapter / partial FT on frozen DINOv2-S | Done (core of this repo). |

## Methods

- Data: TCIA NSCLC-Radiomics, all 422 patients. Input per patient is
  the largest-tumor axial slice rendered exactly as in
  [medical-vlm-eval](https://github.com/qh2162/medical-vlm-eval)
  (soft-tissue window, red GTV contour, 5 cm scale bar), plus a `raw`
  ablation without contour/scale bar. Note `raw` is contour-free,
  not annotation-free: in both conditions the slice is selected
  using the expert GTV annotation (largest tumor cross-section), so
  `raw` results are performance given that oracle slice, and the
  contour-vs-raw delta isolates only the drawn contour plus scale
  bar (removed together), conditional on annotation-assisted slice
  selection (see Limitations). Ground truth: segmented tumor
  volume; secondary target: Cox clinical+imaging risk percentile
  generated nested inside each student outer fold (below; the
  historical flat target was the percentile of the cross-fitted
  out-of-fold score from
  [procova-simulation](https://github.com/qh2162/procova-simulation),
  `results/oof_scores.csv`, `score_combined`, pooled OOF C-index
  0.606); survival for C-index checks.
- **Correction (2026-12-31) — teacher-target leakage.** An earlier
  version of this README claimed the target being out-of-fold meant
  no held-out patient's outcome entered it through Cox training.
  That claim is **incorrect as stated** and is retracted. The Cox
  teacher was cross-fitted on its own event-stratified folds, but
  the student risk head used independent volume-quintile folds:
  the teacher was not refit (nested) inside each student-training
  fold. On average 80.1% of student-test outcomes were inside the
  teacher fit behind each student-training target (every fold; all
  training targets at least 50% exposed), and the percentile
  transform ranked scores over the full 422-patient cohort.
  Historical risk-head and risk-calibration numbers are therefore
  **methodologically compromised**, are preserved unchanged with
  provenance, and should not be quoted as clean out-of-fold
  estimates. A nested-target rerun of the risk head has since been
  run under the frozen protocol in
  [`results/nested_teacher/PROTOCOL.md`](results/nested_teacher/PROTOCOL.md)
  (student folds and alpha rule held fixed; teacher refit nested
  inside each student outer fold); its numbers are reported in the
  risk section below and supersede the historical risk-head numbers
  as the leakage-safe estimate under this student protocol. The
  n = 40 risk-calibration numbers were **not** rerun and remain
  reference-contaminated. Volume results do not use the Cox target
  and are unaffected by this defect. (Before the OOF target, an
  even earlier version used full-cohort apparent Cox scores;
  replacing those reduced but did not eliminate the leakage.)
- **Erratum (2026-12-31) — attention-adapter reproducibility defect
  and target-normalization leakage.** Two distinct defects were found
  in `finetune/train_heads.py`. (1) A later polish commit dedented
  `loss.backward()` / `opt.step()` in `attention_pool_adapter`
  outside the epoch and batch loops, leaving one optimizer update
  per fold instead of 660; git lineage shows the committed
  attention-adapter predictions and the correctly indented code were
  committed together before that polish commit, and the prediction
  blob did not change afterward, so the historical published
  metrics were not generated by the defective indentation. This was
  a reproducibility defect in the published code, now fixed with an
  optimizer-step-count regression test. (2) Separately, both neural
  training functions computed target mean/std on the full cohort
  before the outer fold loop, so held-out targets influenced
  training normalization and the inverse transform in the historical
  attention-adapter and last-block volume results. That two-scalar
  normalization leakage was present when those historical numbers
  were generated; its expected effect is small, but those numbers
  are therefore not strictly out-of-fold. Normalization is now
  computed inside each training fold, guarded by a held-out-target
  perturbation test. All historical numerical results and
  predictions are preserved unchanged; no result was replaced.- Protocol: patient-level 5-fold CV stratified by volume quintile
  (seed 42). Volume numbers below are out-of-fold under this
  protocol. Nested risk numbers are out-of-fold with the teacher
  nested inside each student fold: per outer fold, training targets
  are inner-cross-fitted within the outer-training partition
  (5 event-stratified inner folds, seed 123; percentile
  `rank/(n_train+1)*100` within that partition) and the held-out
  reference comes from a teacher fit on the outer-training
  partition only (train-referenced percentile), with per-fit
  aggregate per-fit provenance (fold, role, counts, lambda; the
  training-ID-set hashes are participant-level provenance and are
  withheld) in `results/nested_teacher/provenance.json`. Historical risk numbers
  carry the correction above. No patient appears in train and test
  of the same student fold.
- Models: ridge / random forest / MLP heads on frozen DINOv2-S CLS
  embeddings (384-d); attention-pooling adapter over patch tokens
  (~50k trainable params, 60 epochs); partial fine-tuning of the last
  transformer block + norm + head (5 epochs, frozen trunk tokens
  cached — identical math to end-to-end partial FT, feasible timing);
  deterministic contour-geometry features (red-pixel counts at several
  thresholds, contour bounding box) with ridge, alone and combined
  with embeddings.
- Calibration: multiplicative / log-log linear / isotonic correction
  of the VLM's volume estimates and affine correction of its risk
  percentile, fitted on part of the 40 evaluated patients and tested
  held-out (leave-one-out and repeated 5-fold, 20 seeds).

Example input (contour condition, patient LUNG1-281; more in
[`examples/`](examples/)):

![Example input slice: axial chest CT at the largest tumor slice, soft-tissue window, with a small red GTV contour in the right lung and a yellow 5 cm scale bar](examples/LUNG1-281.png)

*Figure 0. The exact input the zero-shot VLM saw and the contour
condition used here: largest-tumor axial slice, red GTV contour,
5 cm scale bar. The contour-geometry baseline simply measures that
red contour.*

## Results

### Volume prediction, all 422 patients, out-of-fold

| Method | Spearman rho | MAE log10 | Median pred/GT | Within 2x |
|---|---|---|---|---|
| Contour geometry + ridge | **0.88** | **0.18** | 0.95 | **81%** |
| Embeddings + geometry + ridge | 0.89 | 0.19 | 0.95 | 78% |
| Attention adapter (contour) | 0.70 | 0.28 | 1.04 | 63% |
| Frozen embeddings + ridge (contour) | 0.67 | 0.31 | 0.90 | 56% |
| Frozen embeddings + ridge (raw: contour-free, GTV-selected slice) | 0.46 | 0.37 | 0.85 | 51% |
| Last-block fine-tune, 5 epochs (contour) | 0.37 | 0.40 | 0.87 | 46% |
| Random forest / MLP heads (contour) | 0.49 / 0.53 | 0.38 / 0.40 | 0.80 / 0.70 | 47% / 42% |

![Two log-log scatter plots of out-of-fold predicted versus measured tumor volume for the frozen DINOv2 ridge head: left with contour input, points cluster tighter around the identity line; right with raw input, points are more dispersed and flatter](figures/pred_vs_measured_volume.png)

*Figure 1. Out-of-fold predicted vs measured tumor volume (n = 422,
log-log) for the frozen DINOv2-S + ridge head. Dashed: identity;
dotted: 2x band. The red contour in the input (left) carries much of
the signal; without it (right) predictions compress toward the mean.*

![Grouped bar chart comparing ten volume-prediction methods by MAE in log10 volume and fraction of predictions within 2x of measured; contour-geometry methods have the lowest MAE and highest within-2x fraction, last-block fine-tuning the worst](figures/method_comparison.png)

*Figure 2. Out-of-fold volume prediction by method (n = 422): MAE
log10 (blue, lower is better) and fraction within 2x of measured
(orange, higher is better). Deterministic contour geometry leads;
partial fine-tuning trails.*

Reading the table:

- **Calibration is free once you train on measured targets.** Every
  trained method has median ratio 0.85-1.04, vs the VLM's 0.54. The
  VLM's failure was never ranking; it was scale.
- **A single slice through a frozen natural-image encoder is a weak
  volume sensor** (rho 0.67 contour, 0.46 raw). The contour in the
  image carries much of the signal, and the encoder only partially
  reads it.
- **Deterministic measurement of that same contour is the strongest
  method here.** Counting contour pixels is not learning; it is what
  the segmentation already knows. This is the quantitative version of
  the series' thesis: tools measure, models communicate.
- **Partial fine-tuning was the worst contour-input method** at this
  budget (rho 0.37, MAE log10 0.40, 46% within 2x, vs rho 0.67 for
  the frozen-encoder ridge head on the same folds). The measured
  configuration (`finetune/train_heads.py`, `results/summary.json`):
  last DINOv2-S block + final norm + linear head, AdamW lr 1e-4
  (weight decay 1e-4), batch size 32, 5 epochs — 55 optimizer
  steps per fold — with horizontal-flip augmentation, under the same
  patient-level 5-fold CV as every other method (volume-quintile
  stratified, seed 42; 337-338 training / 84-85 held-out patients per
  fold, n = 422 out-of-fold). Only this single lr/epoch setting was
  run, and no training-split metric, learning-rate or epoch sweep, or
  representation probe is reported, so the mechanism is not measured
  here. *Inference, not a measured finding:* the result is consistent
  with a small training set (337-338 patients) and few steps
  (55 per fold) being enough to disturb the pretrained last-block
  representation — overfitting to the training fold and/or
  catastrophic forgetting of pretrained features — without enough
  data or steps to rebuild a better one; under-training at this
  lr/epoch budget cannot be ruled out from the reported numbers
  either. The attention adapter, which cannot damage the encoder,
  is the better parameter-efficient route here (rho 0.70).

### Same-40 comparison against the zero-shot VLM

On the exact 40 patients the VLM evaluated (our predictions are
out-of-fold from the 422-patient CV):

| Method | Spearman rho | MAE log10 | Median pred/GT | Within 2x |
|---|---|---|---|---|
| VLM zero-shot | 0.85 | 0.32 | 0.54 | 58% |
| Contour geometry + ridge | **0.92** | **0.17** | 0.90 | **80%** |
| Frozen embeddings + ridge (contour) | 0.75 | 0.24 | 0.80 | 75% |
| Attention adapter (contour) | 0.71 | 0.27 | 0.91 | 65% |

### Calibration layer on VLM outputs (n = 40, held-out)

| Correction | MAE log10 (LOO) | Median ratio | Within 2x |
|---|---|---|---|
| None (raw VLM) | 0.32 | 0.54 | 58% |
| Multiplicative (1 param) | 0.22 | **1.00** | **70%** |
| Isotonic | **0.22** | 1.02 | **70%** |
| Log-log linear | 0.24 | 1.04 | 68% |

Repeated 5-fold agrees (multiplicative MAE 0.228 +/- 0.005). The risk
percentile impression also shows a lower observed MAE under affine
correction against the cross-fitted OOF Cox percentile
(MAE 18.7 -> 16.3 percentile points, LOO; **methodologically
compromised** by the teacher-target leakage above — the reference
percentile is contaminated, so this is not a clean held-out
calibration result), though its ranking is
unchanged in expectation — calibration fixes scale, not ordering.
Practical implication: **if you must use a VLM as a measurement
device, budget 30-40 labeled cases for a calibration layer before
budgeting anything for fine-tuning.**

### Risk prediction (secondary) — nested rerun; historical numbers compromised

**Nested rerun (2026-12-31).** With the teacher nested inside each
student outer fold and the student protocol held fixed
(volume-quintile folds seed 42, `StandardScaler` + RidgeCV
generalized-cross-validation alpha rule; frozen protocol in
[`results/nested_teacher/PROTOCOL.md`](results/nested_teacher/PROTOCOL.md),
aggregate results in `results/nested_teacher/summary.json`):

| Method | Spearman vs reference eta | Spearman vs reference percentile | MAE (percentile points) | Survival C-index |
|---|---|---|---|---|
| Frozen embeddings + ridge (contour) | 0.597 | 0.604 | 18.9 | 0.560 |
| Frozen embeddings + ridge (raw) | 0.420 | 0.424 | 21.6 | 0.553 |

The held-out reference itself (per-fold teachers fit on 337-338
patients) has pooled survival C-index 0.604. Primary metrics are
Spearman vs reference eta and survival C-index; percentile MAE is
secondary because the reference teacher (n ~ 337) is slightly
stronger than the inner teachers (n ~ 270) behind the training
targets. Only aggregate results and aggregate per-fit provenance
(counts and lambdas, no training-ID-set hashes) are committed for
this rerun; patient-keyed predictions, fold assignments, individual
risk targets, and full participant-level provenance stay private,
and no new patient-level rows were added.

**Historical numbers (compromised, preserved for provenance).**
Ridge on contour embeddings was observed to predict the flat
cross-fitted OOF Cox risk percentile with rho 0.632, MAE 18.4
points, survival C-index 0.557 (raw input: rho 0.455, MAE 21.5,
C-index 0.553), against the contaminated reference described in
Methods. Do not quote these as clean out-of-fold estimates. The
comparison to the VLM's risk impression (rho 0.63, MAE 18.7 on
n = 40, also reference-contaminated and not rerun) and to the full
radiomics Cox model (CV C-index 0.608) is likewise not a clean
ordering — a single slice is not a prognostic model.

**What the nested-vs-historical difference does and does not show.**
Contour percentile rho moves 0.632 -> 0.604 and raw 0.455 -> 0.424
(MAE 18.4 -> 18.9 and 21.5 -> 21.6; C-index 0.557 -> 0.560 and
0.553 -> 0.553). This difference bundles at least four components
and must not be attributed to leakage alone, nor used to minimize
the defect: (1) removal of held-out-outcome exposure through the
teacher; (2) weaker/noisier training targets — inner teachers
train on ~270 patients vs ~337 for the historical teacher fits,
and each training label is cross-fitted rather than from a model
that saw most of the cohort; (3) percentile definition change
(within-training-partition ranks and a train-referenced reference
vs full-cohort ranks); (4) reference change (per-fold reference
teachers vs one flat mismatched-fold OOF score). Fold scheme and
student alpha rule were held fixed, so they contribute nothing by
construction — unlike an earlier local leakage-safe run under
event-stratified folds with a different alpha rule (contour rho
0.586), which is not comparable to either number here. As a
control, rerunning the historical flat-target workflow in the
rerun environment reproduced the committed historical predictions
exactly (max abs difference 0.0), so environment drift does not
explain the difference. The pure leakage component remains not
isolated; what the rerun establishes is the leakage-safe estimate
under this student protocol, and that the historical numbers were
not it.

## Limitations

- **Contour-free is not annotation-free.** Both input conditions
  render the slice of maximum GTV cross-sectional area, selected
  using the expert annotation. The `raw` condition removes the
  drawn contour and scale bar only; it guarantees the tumor is
  present and maximally visible and leaks tumor z-location and
  maximal-area information, so `raw` numbers (e.g. ridge rho 0.46)
  are not scan-level raw performance. A deployable pipeline would
  need automatic slice selection, whose errors are not measured
  here, and the contour-vs-raw delta does not estimate the value
  of annotation overall.
- Single-slice input caps volume accuracy; the contour-geometry method
  inherits the RTSTRUCT segmentation quality and would need an
  automatic segmenter in deployment (see
  [oncology-agent](https://github.com/qh2162/oncology-agent)'s
  segmentation evaluation, median Dice 0.65 for a classical baseline).
  In other words, the strongest method here measures a human-drawn
  contour — it is a ceiling and a diagnostic, not a deployable
  estimator.
- DINOv2 is a natural-image encoder; a medical foundation encoder or
  multi-slice/3D input would likely rank better. The frozen-encoder
  numbers are a floor, not a ceiling.
- Partial fine-tuning was budget-limited (5 epochs); the negative
  result is about this regime (small data, CPU, few steps), not about
  fine-tuning in general. With a GPU, LoRA on a small open VLM using
  this repo's rendered slices + structured targets is the natural
  next step.
- Calibration results rest on n = 40 from one cohort and one VLM;
  the correction factor itself will not transport to other models or
  sites without refitting — which is precisely why it must be cheap.
- One cohort, one scanner mix, no external validation. Nothing here
  estimates performance on other populations, acquisition protocols,
  or tumor types.
- The 422-patient comparison uses a single CV split (seed 42) and
  reports point estimates without confidence intervals, and partial
  fine-tuning was run at a single lr/epoch setting (see above);
  small differences between methods, and the fine-tuning mechanism,
  should not be over-interpreted.
- Historical risk-head and risk-calibration results are
  methodologically compromised by teacher-target leakage (see
  Methods correction). The nested risk-head rerun supersedes the
  historical risk-head numbers under the same student protocol,
  but its delta to them bundles weaker inner teachers, percentile
  and reference changes with leakage removal, so it does not
  isolate the leakage effect. Risk calibration (n = 40) was not
  rerun and remains reference-contaminated. Volume results are
  unaffected by that defect.
- Not clinical advice; research evaluation on public data only.

## Data availability, ethics, and intended use

- **Source data.** TCIA NSCLC-Radiomics (422 patients), CC BY-NC 3.0,
  doi:[10.7937/K9/TCIA.2015.PF0M9REI](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI).
  The data are public and de-identified; download them from TCIA under
  that license. No DICOM data are redistributed in this repository.
  Two rendered example slices ([`examples/`](examples/)) and
  per-patient out-of-fold predictions keyed by the public TCIA
  patient IDs ([`results/oof_predictions.csv`](results/oof_predictions.csv),
  which reproduces source survival/event fields) **are**
  redistributed adaptations of that CC BY-NC 3.0 material; see
  [`NOTICE`](NOTICE) for scope and attribution. They are not
  MIT-licensed.
- **Companion inputs.** The zero-shot VLM estimates calibrated here
  come from
  [medical-vlm-eval](https://github.com/qh2162/medical-vlm-eval)
  (`results/eval_rows.csv`, n = 40); the Cox risk percentile target
  is the cross-fitted out-of-fold score from
  [procova-simulation](https://github.com/qh2162/procova-simulation)
  (`results/oof_scores.csv`, `score_combined`). Neither file is copied
  into this repo.
- **Model weights.** DINOv2-S weights are downloaded at runtime via
  `torch.hub` from the upstream
  [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
  repository under the Apache License 2.0; they are not
  redistributed here. Note `torch.hub` also downloads and executes
  upstream repository code on the reproducer's machine (currently
  unpinned); see `NOTICE`.
- **Ethics and intended use.** This is a methods comparison on public,
  de-identified research data. It is not a medical device, makes no
  diagnostic or prognostic claim, and must not be used for patient
  care, triage, or treatment decisions. The contour-geometry result
  in particular depends on expert segmentations being present in the
  input image, which will not hold in a clinical workflow.

## Reproducibility

**Smoke check (no downloads).** One command verifies that the
committed predictions reproduce every reported metric and regenerates
both figures into `build/figures/`:

```bash
python scripts/reproduce.py
```

**Full pipeline (DICOM to results).** Needs the full requirements,
the NSCLC-Radiomics download, and the two companion files above:

```bash
pip install -r requirements-full.txt
python scripts/reproduce.py --full \
    --data-root /path/to/nsclc-radiomics \
    --eval-rows /path/to/medical-vlm-eval/results/eval_rows.csv \
    --risk-scores /path/to/procova-simulation/results/oof_scores.csv
```

That runs, in order: slice rendering + frozen embedding extraction
(~20 min on 4 CPU cores), head/adapter/partial-FT training under the
5-fold protocol (~30 min; adapter and last-block fine-tune dominate),
VLM calibration, and figure generation. The individual steps can also
be run directly:

```bash
python -m finetune.extract_embeddings --data-root /path/to/nsclc-radiomics
python -m finetune.train_heads --data-root /path/to/nsclc-radiomics
# risk target nested by default; --risk-mode legacy-oof --risk-scores ...
# reproduces the compromised historical target for provenance only
python scripts/rerun_nested_risk.py --data-root /path/to/nsclc-radiomics \
    --patient-out-dir /path/outside/repo/nested_risk_patient_level
python -m finetune.calibrate_vlm \
    --eval-rows /path/to/medical-vlm-eval/results/eval_rows.csv \
    --risk-scores /path/to/procova-simulation/results/oof_scores.csv
python -m finetune.figures
```

**Seeds and environment.** All randomness is seeded: CV folds,
random forest, and MLP use seed 42 (`SEED` in
`finetune/train_heads.py`); the adapter and last-block fine-tune use
`42 + fold_index` for both PyTorch and NumPy; calibration repeated
5-fold uses seeds 0-19. Dependency versions are pinned in
`requirements.txt` (core, verified on Python 3.12; Python
>=3.11 required) and `requirements-full.txt` (adds PyTorch/pydicom/scikit-image).
CPU thread count is fixed at 4 in the training code.

**Excluded artifact.** `results/embeddings.npz` (~44 MB: frozen
embeddings plus cached 224x224 input tensors for both conditions) is
gitignored and not committed; the extraction step above regenerates
it. Everything else needed to check the numbers — per-patient
out-of-fold predictions and the three summary JSON files — is
committed under [`results/`](results/), and
[`tests/test_results.py`](tests/test_results.py) asserts the summaries
match the predictions.

## Repository structure

```
finetune/
  render.py             DICOM -> largest-tumor slice (contour / raw)
  extract_embeddings.py frozen DINOv2-S embeddings + cached tensors
  nested_teacher.py     nested Cox teacher targets + provenance
  train_heads.py        heads, contour geometry, adapter, partial FT
  calibrate_vlm.py      calibration layer on zero-shot VLM outputs
  figures.py            regenerate figures from committed results
scripts/reproduce.py    one-command smoke / full reproduction
scripts/rerun_nested_risk.py  nested risk-head rerun (aggregate out)
results/nested_teacher/ frozen protocol, aggregate summary, provenance
tests/                  unit, smoke, and committed-results tests
results/                OOF predictions + summary JSON (embeddings excluded)
figures/  examples/     README figures and example input slices
docs/feasibility.md     why full VLM fine-tuning was ruled out on CPU
medical_vqa/            second study: Qwen2.5-VL-3B LoRA on VQA-RAD/SLAKE
```

## Related projects

- [medical-vlm-eval](https://github.com/qh2162/medical-vlm-eval) — the
  zero-shot VLM evaluation this project adapts: same rendered slices,
  same 40 patients, volume/risk impressions and their bias.
- [oncology-agent](https://github.com/qh2162/oncology-agent) — the
  imaging + Cox prognostic model behind the risk-percentile target,
  and the segmentation baseline referenced in Limitations.
- [procova-simulation](https://github.com/qh2162/procova-simulation) —
  trial-design simulation asking what prognostic-covariate adjustment
  (the risk score above) buys in sample size.

## Citation

If you use this software, please cite it (see also
[`CITATION.cff`](CITATION.cff)):

```bibtex
@software{huang2026medicalvlmfinetune,
  author  = {Huang, Qiao},
  title   = {Medical VLM Adaptation on a CPU Budget: Calibration,
             Frozen Encoders, and Partial Fine-Tuning},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/qh2162/medical-vlm-finetune},
  license = {MIT}
}
```

Please also cite the source data (full TCIA-prescribed citations
in [`NOTICE`](NOTICE)): Aerts et al., *Data from
NSCLC-Radiomics*, The Cancer Imaging Archive,
doi:10.7937/K9/TCIA.2015.PF0M9REI; Aerts et al., *Decoding tumour
phenotype by noninvasive imaging using a quantitative radiomics
approach*, Nature Communications 2014, doi:10.1038/ncomms5006;
Clark et al., *The Cancer Imaging Archive (TCIA)*, Journal of
Digital Imaging 2013.

## License

Original code and documentation are released under the
[MIT License](LICENSE). That license does **not** cover everything
in this tree: the rendered example slices, `results/oof_predictions.csv`,
and figures derived from per-patient values are adaptations of
TCIA NSCLC-Radiomics data under CC BY-NC 3.0 (noncommercial use
only, with attribution). DINOv2 (Apache-2.0) weights are not
redistributed. For the `medical_vqa/` study, VQA-RAD/SLAKE data
and the Qwen2.5-VL-3B base model (Qwen Research License,
non-commercial) are not redistributed. See [`NOTICE`](NOTICE) for
the full scope, attribution, and change notices, and
[`medical_vqa/README.md`](medical_vqa/README.md).
