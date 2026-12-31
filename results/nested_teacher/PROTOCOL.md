# Nested teacher rerun — frozen protocol

Frozen: 2026-12-31T22:25Z, before any nested model execution in this
track. Base commit `f7151cc` (local claim-correction commit on top of
remote `3daccbc`). CPU only. Historical result files are not
overwritten; new aggregate results go to `results/nested_teacher/`
in the repository copy and patient-keyed artifacts stay outside the
repository (see Publication boundary).

## Question

What are the contour- and raw-embedding ridge risk-head metrics when
the Cox teacher target is generated nested inside each student outer
fold, holding the student protocol fixed at its historical setting?
This replaces the compromised historical risk-head numbers (contour
Spearman rho 0.632, MAE 18.4, C 0.557; raw rho 0.455, MAE 21.5,
C 0.553) as the leakage-safe estimate under this student protocol.
It does not by itself isolate the pure leakage effect (see
Interpretation limits, pre-registered below).

## Cohort and inputs (verified present before freezing)

- TCIA NSCLC-Radiomics, n = 422, patient order = `patient_id` in the
  cached embeddings file; features table reindexed to that order.
- Features/clinical/survival table
  `nsclc-radiomics/output/features_merged_clinical.csv`,
  sha256 `63345eb0bec6fbe3c44a044d3e8d66c958cd612479424e1b37f4f59ff9e3b15b`.
- Cached frozen DINOv2 embeddings `embeddings.npz`
  (`emb_contour`, `emb_raw`, each 422 x 384; tensors not used),
  sha256 `1bacfec0dc1f00581e6ff3e8e63f82df1b3feabbb44be8b68d8d0fc7efc38785`.
  Embeddings are reused as-is; no re-extraction, no GPU.
- Historical teacher scores `procova-simulation/results/oof_scores.csv`
  (`score_combined`), sha256
  `7462022948edfb71804c2ab0618756d879f223c74b4ce73424f5b87e16efb0d7`,
  used only for the historical-workflow control and bridge metrics,
  never as a nested target or reference.
- Environment: Python 3.12.3, scikit-learn 1.10.0, scipy 1.18.1,
  pandas 3.1.2, numpy 2.5.5 (local venv). Historical environment is
  not fully recorded; the historical-workflow control below checks
  whether this environment reproduces the historical predictions.

## Preserved from the historical workflow (student side, exact)

- Outer folds: patient-level 5-fold CV stratified by tumor-volume
  quintile (`pd.qcut(shape_volume_cm3, 5)`), `StratifiedKFold(5,
  shuffle=True, random_state=42)` — identical construction and seed
  to `finetune/train_heads.py`.
- Student heads: ridge on `emb_contour` and on `emb_raw`,
  `StandardScaler` + `RidgeCV(alphas=logspace(-1, 4, 26))` with
  scikit-learn's default generalized cross-validation alpha rule
  (`cv=None`), fit on each outer-training partition, predict the
  held-out partition. Per-fold chosen alphas are recorded (they were
  not recorded historically).
- Teacher identity: ridge Cox (Breslow, `-loglik + lambda/2||beta||^2`,
  L-BFGS-B), 51 covariates = 5 clinical (`age`, `clinical.T.Stage`,
  `Clinical.N.Stage`, `Clinical.M.Stage` binarized >0, `gender`
  binarized male) + 46 imaging (`shape_`/`fo_`/`glcm_` columns in
  table order), preprocessing median-impute / 1-99% clip /
  standardize fit on teacher-training rows only, lambda grid
  {0.1, 1, 10, 100, 1000} by inner 5-fold CV pooled C-index, ties to
  larger lambda, inner seed 123. This mirrors the historical teacher.
- Survival C-index definition: Harrell, as in `train_heads.c_index`.

## Changed (the nesting remediation, and only this)

- Per student outer fold k, teacher targets for outer-training
  patients are inner-cross-fitted: the outer-training partition
  (n = 337-338) is split into 5 event-stratified inner folds
  (seed 123, fresh RNG per outer fold); each inner fold is scored by
  a teacher fit on the other inner folds only (n ~ 270), with its
  own lambda selection strictly inside that teacher's training set.
  No held-out patient (outcome, feature, or rank) enters any fit,
  preprocessing statistic, lambda choice, or percentile.
- Training target percentile: `rank/(n_train+1)*100` within the
  outer-training partition only (average ranks for ties), replacing
  the historical full-422 `rankdata/len*100`.
- Held-out reference: a separate reference teacher fit on the full
  outer-training partition scores held-out patients from features
  only. Reference percentile is train-referenced ECDF of the
  inner-OOF training scores:
  `(count(<) + 0.5*count(=))/(n_train+1)*100`.
- Fold-membership enforcement and per-fit provenance (30 fits:
  5 inner + 1 reference per outer fold) via
  `finetune/nested_teacher.py`; any teacher-train/held-out overlap
  raises before fitting.

Expected compute: 30 teacher fits, each with 25-fit lambda
selection, i.e. ~780 ridge-Cox fits on n ~ 216-338, p = 51, plus
10 student ridge fits. Minutes on CPU; actual wall time recorded.

## Metrics (pre-registered)

Primary, per condition (contour, raw), pooled over the 422 held-out
predictions:

1. Spearman rho of student prediction vs held-out reference eta.
2. Survival C-index of student prediction.

Secondary: Spearman rho and MAE (percentile points) vs the
train-referenced reference percentile — the closest analogue of the
historical rho/MAE, but against a different (nested, train-
referenced) reference, so deltas bundle reference change with
everything else. Percentile MAE additionally mixes a small
teacher-strength difference (reference teacher n ~ 337 vs inner
teachers n ~ 270 behind the training targets).

Bridge/control (labelled, not leakage-safe claims): (a) recompute
historical metrics from committed `results/oof_predictions.csv`;
(b) rerun the historical flat-target student workflow in this
environment and compare predictions/alphas to the committed ones;
(c) Spearman of nested predictions vs the historical full-cohort
percentile. Also report reference-eta pooled C-index and its
Spearman vs historical `score_combined` as teacher-strength context.

No acceptance/win bar: this is a correction rerun. Whatever the
numbers are, they are reported as the nested estimate and the
historical numbers stay labelled compromised.

## Interpretation limits (pre-registered, do not minimize)

The nested-vs-historical delta bundles at least four components and
must not be attributed to leakage alone, nor used to minimize the
defect: (1) removal of held-out-outcome exposure through the
teacher (the leakage component, expected small but not isolated
here); (2) weaker/noisier training targets — inner teachers train
on ~270 patients vs ~337 for the historical teacher fits, and each
training label is cross-fitted rather than from a model that saw
80% of the cohort; (3) percentile definition change (within-train
`rank/(n+1)` and train-referenced ECDF vs full-cohort rank);
(4) reference change (per-fold reference teachers vs one flat
mismatched-fold OOF score). Fold scheme and student alpha rule are
held fixed, so they contribute nothing to the delta by construction
— unlike the earlier local leakage-safe run under event-stratified
folds with a different alpha rule (contour rho 0.586), which is not
comparable to either number here. Environment drift is bounded by
control (b).

## Out of scope for this rerun

- VLM risk calibration (n = 40): not rerun. Its historical numbers
  remain reference-contaminated and labelled compromised; nesting
  that track needs a separate lambda policy decision for
  leave-one-out teacher refits. The legacy apparent-score fallback
  in `calibrate_vlm.py` is disabled by default in code regardless.
- Volume heads, adapter, partial fine-tuning: unchanged, not rerun.
- No push. Separate local commit only.

## Artifacts and publication boundary

Repository (`results/nested_teacher/`): this protocol, aggregate
`summary.json`, `provenance.json` (30 records: fold id, role,
n_teacher_train, SHA-256 of sorted training patient IDs, lambda,
feature-list hash, timestamp — hashes only, no ID lists), and
`checksums.sha256`. No new patient-level rows are added to the
repository; the already-public patient-keyed
`results/oof_predictions.csv` is untouched.

Outside the repository (local track directory): patient-keyed
nested predictions, per-fold training targets, fold assignments,
and the independent recomputation of all reported metrics from the
saved predictions. Flag for any future push decision: publishing
the patient-keyed nested predictions would be new patient-level
rows keyed by public TCIA IDs (same ID keying as the already-public
OOF file, but new values); it needs an explicit decision and is
not included in this commit.

## Publication amendment (2026-12-31, post-freeze)

Artifact-boundary change only; the scientific protocol above is
unchanged and was executed as frozen. Superseding the artifact list
above: the committed `provenance.json` is aggregate-only (30 records:
fold id, role, counts, lambda, feature-list hash, timestamp). The
per-fit SHA-256 hashes of sorted training patient IDs are
participant-level provenance and are withheld from the repository,
along with patient-keyed predictions, fold assignments, and
individual risk targets, which remain private outside the repo.
Aggregate results, this protocol, the implementation, and tests are
the publishable artifacts.
