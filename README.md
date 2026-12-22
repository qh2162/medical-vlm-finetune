# Medical VLM Adaptation on a CPU Budget: Calibration, Frozen Encoders, and Partial Fine-Tuning

Author: Qiao Huang (qh2162)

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
frozen DINOv2 encoder over all 422 patients is well calibrated but
ranks worse than the VLM from a single slice (rho 0.67-0.71); adding
deterministic contour measurements — counting the pixels of the red
contour that was already in the VLM's input image — beats the VLM on
every metric (rho 0.88, MAE log10 0.18, 81% within 2x). Partial
fine-tuning of the encoder's last block on CPU underperforms freezing
it. Measurement beats intuition, and calibration beats fine-tuning at
this scale.**

## Feasibility first

Hardware: 4 throttled CPU cores, ~8 GB RAM, no GPU. Four routes were
assessed before building (details in `docs/feasibility.md`):

| Route | Verdict |
|---|---|
| LoRA fine-tune a small open VLM (2B) | Infeasible: weights alone ~4 GB bf16; CPU throughput orders of magnitude too low. One training step through a single DINOv2-S block (22M model) takes 2.7 s here. Needs one >=16 GB GPU. |
| Fine-tune via Gemini API | Not available: no tunable model in the Gemini API / AI Studio since May 2025; tuning is enterprise-Cloud only, no free tier. |
| Calibration layer on VLM outputs | Done (below). |
| Train heads / adapter / partial FT on frozen DINOv2-S | Done (core of this repo). |

## Methods

- Data: TCIA NSCLC-Radiomics, all 422 patients. Input per patient is
  the largest-tumor axial slice rendered exactly as in medical-vlm-eval
  (soft-tissue window, red GTV contour, 5 cm scale bar), plus a `raw`
  ablation without contour/scale bar. Ground truth: segmented tumor
  volume; secondary target: Cox clinical+imaging risk percentile from
  oncology-agent; survival for C-index checks.
- Protocol: patient-level 5-fold CV stratified by volume quintile
  (seed 42). Every number below is out-of-fold. No patient appears in
  train and test of the same fold.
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

## Results

### Volume prediction, all 422 patients, out-of-fold

| Method | Spearman rho | MAE log10 | Median pred/GT | Within 2x |
|---|---|---|---|---|
| Contour geometry + ridge | **0.88** | **0.18** | 0.95 | **81%** |
| Embeddings + geometry + ridge | 0.89 | 0.19 | 0.95 | 78% |
| Attention adapter (contour) | 0.71 | 0.28 | 1.04 | 63% |
| Frozen embeddings + ridge (contour) | 0.67 | 0.31 | 0.90 | 56% |
| Frozen embeddings + ridge (raw) | 0.46 | 0.37 | 0.85 | 51% |
| Last-block fine-tune, 5 epochs (contour) | 0.37 | 0.40 | 0.87 | 46% |
| Random forest / MLP heads (contour) | 0.49 / 0.53 | 0.38 / 0.40 | 0.80 / 0.70 | 47% / 42% |

![Predicted vs measured volume](figures/pred_vs_measured_volume.png)
![Method comparison](figures/method_comparison.png)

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
- **Partial fine-tuning hurt** at this budget (rho 0.37): 5 epochs at
  lr 1e-4 on 337 training patients per fold moves the last block
  enough to damage the representation without enough data/steps to
  rebuild it. The attention adapter, which cannot damage the encoder,
  is the better parameter-efficient route here (rho 0.71).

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
percentile impression also improves under affine correction
(MAE 19.5 -> 16.8 percentile points, LOO), though its ranking is
unchanged in expectation — calibration fixes scale, not ordering.
Practical implication: **if you must use a VLM as a measurement
device, budget 30-40 labeled cases for a calibration layer before
budgeting anything for fine-tuning.**

### Risk prediction (secondary)

Ridge on contour embeddings predicts the Cox risk percentile with
rho 0.64, MAE 18.3 points, survival C-index 0.56 (raw input: rho 0.46,
C-index 0.55). Comparable to the VLM's risk impression (rho 0.64,
MAE 19.5 on n = 40) and below the full radiomics Cox model
(C-index 0.608) — a single slice is not a prognostic model.

## Limitations

- Single-slice input caps volume accuracy; the contour-geometry method
  inherits the RTSTRUCT segmentation quality and would need an
  automatic segmenter in deployment (see oncology-agent's segmentation
  evaluation, median Dice 0.65 for a classical baseline).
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
- Not clinical advice; research evaluation on public data only.

## Reproduce

```bash
pip install -r requirements.txt
# render slices + extract frozen embeddings (needs NSCLC-Radiomics DICOM)
python -m finetune.extract_embeddings --data-root /path/to/nsclc-radiomics
python -m finetune.train_heads --data-root /path/to/nsclc-radiomics
python -m finetune.calibrate_vlm --eval-rows /path/to/medical-vlm-eval/results/eval_rows.csv
python -m finetune.figures
python tests/test_smoke.py
```

Per-patient out-of-fold predictions: `results/oof_predictions.csv`;
summaries: `results/summary.json`, `results/calibration.json`,
`results/same40_comparison.json`. Example input slices: `examples/`.
Data: TCIA NSCLC-Radiomics (CC BY-NC 3.0), doi:10.7937/K9/TCIA.2015.PF0M9REI.
