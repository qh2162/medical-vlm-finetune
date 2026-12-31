# B1 Rerun / B2 Results — Filled 2026-12-30

Author: Qiao Huang
Status: filled from locally verified prediction files (per-item
predictions are not redistributed in this repository; each
1,061 lines; sha256 B1
`54397034de96785776c49d4a4768920559700c89ba60fe8cbe2aa97e4554a390`,
B2 `c5f9641e17eddd60b017c9e917fe69c4a7bbf3636f41577a0dcd6e11a396319f`),
re-scored locally with `score.py` / `stats_compare.py`
(`results/b1_vs_b2_verdict.json`). Full ~2 GB output
archives remain in private archive storage; adapter/archive sha256 and trainer
eval_loss were not collected locally and are marked as such —
nothing below is estimated.

## Run identification

| Field | B1 (frozen control) | B2 (projector unfrozen) |
|---|---|---|
| Run | B1 cloud run | B2 cloud run |
| GPU | A10G 24 GB | A10G 24 GB |
| Train steps / speed | 924 / ~9.5 s/step | 924 / ~10.0 s/step |
| Archive sha256 / size | not collected (archive in private archive storage) | not collected (archive in private archive storage) |
| Predictions sha256 | 54397034...a390 (above) | c5f9641e...319f (above) |
| eval_loss by epoch | not collected locally | not collected locally |

## Table 1. B1 rerun vs archived Kaggle B1 (reproduction gate)

Archived Kaggle B1 = cell outputs 2026-12-27, tar not persisted.
SLAKE test n=1,061 (closed 416 / open 645).

| Metric | Archived B1 (Kaggle T4) | B1 rerun (cloud GPU) | Delta |
|---|---|---|---|
| Overall | 0.834 | 0.8340 | 0.0000 |
| Closed accuracy | 0.858 | 0.8534 | -0.0046 |
| Open recall | 0.819 | 0.8216 | +0.0026 |
| Open exact match | 0.758 | 0.7581 | +0.0001 |
| Color (n=34) | 0.912 | 0.9412 | +0.0292 |
| Position (n=186) | 0.713 | 0.7343 | +0.0213 |
| KG (n=148) | 0.892 | 0.7828 | -0.1092 |
| Abnormality (n=150) | 0.739 | 0.7187 | -0.0203 |
| Plane (n=58) | 1.000 | 1.0000 | 0.0000 |
| Yes-gap | -0.002 | -0.0028 | -0.0008 |
| eval_loss epoch 1 / 2 / 3 | 0.176 / 0.138 / 0.145 | not collected | — |
| Train steps | 924 | 924 | — |

Note: archived category values were rounded cell-output summaries;
category-level deltas (notably KG) are not gated. The gated
quantity is overall.

95% CIs, B1 rerun: overall [0.8105, 0.8548], closed
[0.8173, 0.8870], open recall [0.7951, 0.8491].

Reproduction verdict:
- [x] |overall delta| <= 0.01 — reproduced exactly (0.8340 vs
      0.834); B1 rerun is the B2 control.
- [ ] 0.01 < |delta| <= 0.02
- [ ] |delta| > 0.02

## Table 2. B2 vs B1 rerun (pre-registered contrast)

Single variable: `freeze_multi_modal_projector: false` +
`additional_target: merger`. Everything else identical
(fp16, 1x16, 589824, plain, 3 epochs, lr 1e-4 cosine, 924 steps).

| Metric | B1 rerun | B2 | Delta |
|---|---|---|---|
| Overall | 0.8340 | 0.8466 | +0.0126 [95% CI -0.0019, +0.0280] |
| Closed accuracy | 0.8534 | 0.8678 | +0.0144 (McNemar b=10, c=16, p=0.3269) |
| Open recall | 0.8216 | 0.8329 | +0.0113 |
| Open exact match | 0.7581 | 0.7736 | +0.0155 |
| Color (n=34) | 0.9412 | 1.0000 | +0.0588 |
| Position (n=186) | 0.7343 | 0.7428 | +0.0085 |
| KG (n=148) | 0.7828 | 0.8031 | +0.0203 |
| Abnormality (n=150) | 0.7187 | 0.7237 | +0.0050 |
| Plane (n=58) | 1.0000 | 1.0000 | 0.0000 |
| Organ (n=253) | 0.8999 | 0.9038 | +0.0040 |
| Modality (n=108) | 0.9444 | 0.9722 | +0.0278 |
| Quantity (n=52) | 0.7308 | 0.7885 | +0.0577 |
| Shape (n=7) | 1.0000 | 0.8571 | -0.1429 |
| Size (n=65) | 0.9231 | 0.9231 | 0.0000 |
| Yes-gap | -0.0028 | -0.0113 [CI -0.0451, +0.0254] | -0.0085 |
| Mean answer length (tokens) | 1.41 | 1.39 | -0.02 |
| eval_loss epoch 1 / 2 / 3 | not collected | not collected | — |

B2 95% CIs: overall [0.8250, 0.8671], closed [0.8341, 0.9014],
open recall [0.8077, 0.8585].

### Pre-registered verdict rules

WIN requires all three (ABLATION_PLAN.md):
1. Overall delta >= +0.02. Observed +0.0126 -> fail.
2. Paired bootstrap 95% CI excludes 0. Observed
   [-0.0019, +0.0280] -> fail (includes 0).
3. Color candidate >= 0.20. Observed 1.0000 -> pass.

`stats_compare.py` verdict line, verbatim:
`VERDICT: NO WIN (delta +0.0126 vs bar +0.02, CI includes 0)`

Stop rule: B2 eval_loss epoch shape not collected locally
(trainer log remains in the private archive), so the eval_loss stop
rule cannot be evaluated from local artifacts. The test-side
harm signals that defined the B4 failure are absent: no overall
regression, no Yes-gap widening (-0.0113 vs B4 +0.087), no
category collapse except Shape (n=7, one question).
- B5 (vision-tower unfreeze): remains cut; B2 gives no contrary
  signal strong enough to reopen it (NO WIN).

Watchpoint reading:
- Position: +0.0085, small positive; position remains the weak
  category (0.7428) but did not regress.
- Yes-gap: -0.0113, stays near zero; no prior amplification.
- Finding-prior analogue: Abnormality +0.0050, closed +0.0144
  with McNemar p=0.3269 — no measurable movement, no harm.

## Table 3. Dual-track scoring (strict headline, others alongside)

Judge: `gemini-3.5-flash-lite`, rubric v1, 645 open per run.
Judge numbers are analysis only and never replace strict.
Normalized track run locally 2026-12-30
(`results/dual_b{1,2}.json`).

| Track | B1 rerun | B2 |
|---|---|---|
| Strict overall (headline) | 0.8340 | 0.8466 |
| Strict closed / open recall | 0.8534 / 0.8216 | 0.8678 / 0.8329 |
| Normalized overall (delta vs strict) | 0.8340 (+0.0000) | 0.8466 (+0.0000) |
| Normalized verdict changes (closed changes) | 0 (0) | 0 (0) |
| Judge semantic acc. (partial = 0.5) [CI] | 0.8047 [0.7767, 0.8341] | 0.8194 [0.7915, 0.8473] |
| Judge correct-only [CI] | 0.7767 [0.7457, 0.8093] | 0.7891 [0.7581, 0.8202] |
| Judge verdicts {correct, partial, incorrect} | {501, 36, 108} | {509, 39, 97} |

Normalized delta is exactly zero on both runs: after LoRA
training under the plain prompt, the synonym table flips no
verdict — lexical false negatives of the table's kind are not
present in these predictions. Judge track completed 2026-12-31
(gemini-3.5-flash-lite, rubric v1, 645 open per run): semantic
accuracy (partial = 0.5) B1 0.8047, B2 0.8194; paired diff
+0.0147, bootstrap 95% CI [-0.0023, +0.0326] includes 0;
correct-only McNemar B1-only 15 / B2-only 23, p=0.256.
Protocol note: exact-input dedupe — identical (question, gold,
prediction) inputs share one verdict; 150 unique calls covered
247 uncovered items and 561 reuse entries were materialized with
provenance, original 482 cache entries preserved. Judge is
supplementary; B2 NO WIN verdict unchanged. Judge limitations:
single judge model, no human-adjudicated validation sample, and
stochastic verdicts across calls, so exact-input reuse is a
protocol choice rather than a re-measurement.

## Interpretation

B2 is a NO WIN under the pre-registered rules. At SLAKE scale (4,918 training QA),
unfreezing the 36.7M-parameter projector does not collapse,
does not widen the Yes-gap, and is small-positive in nearly
every category (+1.26 overall points, CI includes 0). Read
against B4 at VQA-RAD scale (1,608 QA: overall 0.613, below
frozen, Yes-gap +0.087, eval_loss rising every epoch), the
contrast is consistent with a data-scale reading — the
projector parameters are not inherently harmful — but that
mechanism is a hypothesis, not established: dataset,
training-set size, and task mix all differ. The gain at
4,918 QA is positive in sign but its CI includes 0 and it is below
the pre-registered practical bar, so frozen LoRA remains the
recommended recipe at this scale, and B5 stays cut.

## Provenance

- B1 rerun / B2: cloud GPU runs (A10G 24 GB), run in
  parallel 2026-12-30, A10G 24 GB, fp16, 1x16, 589824, plain,
  924 steps each. This supersedes the planned 2027-01-02 Kaggle
  rebuild; the Kaggle quota reset is no longer on the critical
  path for B1/B2.
- Predictions downloaded and verified locally (1,061 lines each,
  sha256 above; local re-score matches the in-job aggregates).
  Full output archives (~2 GB each) remain in private archive storage; adapter and
  archive sha256, trainer eval_loss, and cost ledger were not
  collected locally at fill time.
- No protocol deviation is known; B1 overall reproduced the
  archived Kaggle value exactly (0.8340 vs 0.834).
