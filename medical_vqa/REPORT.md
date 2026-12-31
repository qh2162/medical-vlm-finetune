# Medical VQA Adaptation of Qwen2.5-VL-3B: Experiment Report

Author: Qiao Huang
Runs reported here: 2026-12-26 to 2026-12-30 (Kaggle T4 and
cloud GPU A10G, fp16)
Status: VQA-RAD main run, SLAKE baselines, resolution probe (B0),
SLAKE frozen-LoRA control (B1), VQA-RAD projector-unfreeze
ablation (B4), and SLAKE projector unfreezing (B2, with a B1
rerun as its control) complete. B4 failed its pre-registered win
bar and overfit; B2 is a NO WIN under the same rules (Section
4.9); vision-tower unfreezing (B5) remains cut.

## Executive summary

One causal chain, five links, each closed by a controlled contrast
rather than by intuition:

1. **Formatting is not the bottleneck; the prompt can be the
   problem.** A format-constrained prompt was neutral on VQA-RAD
   (overall 0.564 -> 0.563) and harmful on SLAKE (0.585 -> 0.541),
   collapsing the Color category to 0.029 (n=34). After LoRA
   training under the plain prompt, SLAKE Color reached 0.912 in the archived B1 run — the
   collapse was a prompt artifact, not a perception limit. Plain
   prompting is fixed for every fine-tuned run, and the LoRA gain
   cannot be dismissed as format learning.
2. **Resolution is not the bottleneck (B0).** Quadrupling the pixel
   budget moved SLAKE zero-shot overall 0.568 -> 0.577 -> 0.581
   across 262144 / 589824 / 1048576 tiers, CIs fully overlapping,
   Color peaking at the middle tier, Position flat at ~0.52.
   Resolution is locked at 589824; high-resolution training was
   falsified before it could consume the quota.
3. **Frozen-vision LoRA is the strong control (B1).** On SLAKE
   (4,918 training QA), rank-16 LoRA with vision tower and
   projector frozen took overall 0.577 -> 0.834 at matched locked
   resolution (+25.7 points as an aggregate difference; no paired
   CI is retained for this contrast), closed 0.688 -> 0.858, open
   recall 0.497 -> 0.819, Yes-gap -0.002. (The processor-default
   zero-shot baseline was 0.585; see Section 4.4.) That matches
   published
   LLaVA-Med 7B closed accuracy (0.853) at less than half the model
   size, with the contamination and split caveats of Section 7.
   On VQA-RAD (1,608 QA) the same recipe gained 7.0 points
   (0.564 -> 0.634) and stayed below LLaVA-Med — data scale, not
   recipe, is the visible difference.
4. **Visual-side unfreezing is falsified at small data scale (B4).**
   The error taxonomy said finding priors were the unmoved class
   (50 -> 49 of 144 locked open errors), so the projector was
   unfrozen as the single-variable ablation. It overfit: 36.7M
   merger parameters on 1,608 QA took overall to 0.613, below the
   frozen 0.634 (win bar >= 0.664 not met), widened the Yes-gap
   from +0.052 to +0.087, and raised validation eval_loss every
   epoch (0.815 -> 0.892 -> 1.031). Extra capacity was spent
   fitting the answer distribution, amplifying the prior it was
   meant to fix.
5. **Gating follows the evidence.** Vision-tower unfreezing (B5)
   is cut — if the smaller projector overfits at 1,608 QA, the ViT
   will overfit harder. SLAKE projector unfreezing (B2, 4,918 QA,
   ~3x the data) was registered as the data-scale control, with
   lowered expectations and a stop rule (Section 5, unchanged).
6. **At 3x data the projector stops hurting, but does not clear
   the bar (B2).** B1 was retrained and B2 run on cloud GPU on
   2026-12-30 (Section 4.9). The B1 rerun reproduced the archived
   Kaggle overall exactly (0.8340 vs 0.834). B2 scored overall
   0.8466, paired delta +0.0126 [95% CI -0.0019, +0.0280] —
   below the pre-registered +2-point bar with CI including 0, so
   the verdict is NO WIN. But none of the B4 harm signals
   appeared: Yes-gap -0.011 (B4: +0.087), Color 1.000, nearly
   every category small-positive. The parameters are not
   inherently harmful. A data-scale explanation is consistent
   with the contrast but not established: dataset, training-set
   size, and task mix all differ between B4 and B2.
   Frozen LoRA remains the recommended recipe at this scale.

What remains genuinely open: whether finding priors move at larger
data scale (B2 moved them immeasurably: Abnormality +0.005),
how much of the open-question error is semantic rather than
lexical (normalized track: exactly zero verdict flips on both
cloud GPU runs; judge track completed 2026-12-31, B1 0.8047 /
B2 0.8194 semantic accuracy, paired CI includes 0), and
image-disjoint / seed-variance estimates. Cross-dataset transfer
degrades (-3.6 points vs the locked-resolution zero-shot anchor),
reported as a diagnostic. Numbers carry
provenance labels throughout (Section 8): some artifacts were lost
with ephemeral sessions, and those numbers are archived outputs,
labeled as such, never re-estimated.

## 1. Question

Does parameter-efficient LoRA adaptation of a small general-purpose VLM
(Qwen2.5-VL-3B-Instruct) on in-domain medical VQA data close the gap to
published medical-VLM baselines (LLaVA-Med 7B), and which components
actually need to move? A secondary question, carried from an earlier
NSCLC volume-estimation LoRA study that failed at 337 cases: at what
training-set size does LoRA start to beat zero-shot prompting on
short-answer medical tasks?

Short answer so far: on SLAKE (4,918 training QA), frozen-vision
LoRA shows an observed aggregate difference of +25.7 overall
points vs the locked-resolution zero-shot aggregate
(post-selection test reuse; see Limitations in README.md), and
its closed-question score is numerically above the published
LLaVA-Med 7B number at less than half the model size (different
protocol/selection history; not an established equivalence).
On VQA-RAD (1,608 training QA after a validation carve-out), the gain
is 7.0 points and the model remains below LLaVA-Med. Error analysis
shows the remaining failures are concentrated in finding priors and
left/right convention, not answer formatting and not input resolution.

## 2. Setup

- Base model: `Qwen/Qwen2.5-VL-3B-Instruct`, LLaMA-Factory SFT + LoRA
  (rank 16, alpha 32, dropout 0.05, all LM linear layers), vision
  tower and multimodal projector frozen unless stated otherwise.
- Training: lr 1e-4, cosine schedule, warmup ratio 0.03, 3 epochs,
  effective batch 16, fp16 on a single Tesla T4 (16GB),
  `image_max_pixels: 589824`, cutoff_len 1024, `save_only_model: true`.
- Datasets, official splits only. VQA-RAD: 315 images, train pool
  1,797 QA (1,608 train + 189 image-grouped validation carve-out,
  seed 42), test 451 (closed 272 / open 179). SLAKE English subset:
  train 4,918 usable QA (one empty-answer record dropped) over 450
  images, val 1,053 / 96, test 1,061 (closed 416 / open 645) / 96.
- Evaluation: greedy decoding, temperature 0, max 16 new tokens.
  Closed questions: exact-match accuracy after normalization. Open
  questions: token recall (LLaVA-Med protocol) plus exact match.
  Open / closed / overall always reported separately; bootstrap 95%
  CIs; per-category breakdown; predicted-yes rate vs gold yes rate
  (Yes-gap) on closed questions.
- Two prompt modes were compared at baseline: plain, and a
  format-constrained prompt demanding a one-to-three-word answer.
  Plain is the fixed protocol for every fine-tuned run (Section 4.2
  explains why).
- Published references (not re-run): LLaVA-Med 7B fine-tuned —
  VQA-RAD open recall 0.615 / closed 0.842; SLAKE open 0.831 /
  closed 0.853. LLaVA-1.5 zero-shot — VQA-RAD 0.500 / 0.651;
  SLAKE 0.782 / 0.632.

## 3. Headline results

| Run | Closed | Open recall | Open exact | Overall | n |
|---|---|---|---|---|---|
| VQA-RAD zero-shot plain (processor-default resolution) | 0.739 | 0.299 | 0.196 | 0.564 | 451 |
| VQA-RAD zero-shot plain (locked 589824) | 0.732 | 0.282 | — | 0.555 | 451 |
| VQA-RAD zero-shot format | 0.732 | 0.307 | 0.212 | 0.563 | 451 |
| VQA-RAD LoRA plain | 0.798 | 0.384 | 0.262 | 0.634 | 451 |
| VQA-RAD LoRA format | 0.798 | 0.381 | 0.251 | 0.632 | 451 |
| SLAKE zero-shot plain (processor-default resolution) | 0.697 | 0.512 | 0.450 | 0.585 | 1061 |
| SLAKE zero-shot plain (locked 589824, B0) | 0.688 | 0.497 | — | 0.577 | 1061 |
| SLAKE zero-shot format | 0.719 | 0.426 | 0.316 | 0.541 | 1061 |
| SLAKE LoRA frozen (B1) plain | 0.858 | 0.819 | 0.758 | 0.834 | 1061 |
| SLAKE adapter -> VQA-RAD cross-eval | 0.724 | 0.207 | 0.112 | 0.519 | 451 |
| VQA-RAD projector unfrozen (B4) plain | 0.776 | 0.365 | 0.268 | 0.613 | 451 |
| SLAKE LoRA frozen, rerun (B1, cloud GPU) | 0.853 | 0.822 | 0.758 | 0.834 | 1061 |
| SLAKE LoRA + projector unfrozen (B2) | 0.868 | 0.833 | 0.774 | 0.847 | 1061 |

Provenance labels matter for this table; see Section 8. VQA-RAD LoRA
numbers are archived notebook cell outputs (adapter and predictions
were lost with the session) and were evaluated at processor-default
resolution; B4 ran at locked 589824, so the B4-vs-frozen comparison
carries that resolution note. For B0/B1/B4, the summaries, metrics,
and printed sha256 are persisted in notebook cell outputs, but a
2026-12-28 read-only audit found all six Kaggle Quick Save versions
show 0 output files — the tar artifacts themselves were not
persisted via Quick Save and their predictions/adapter file bodies
are lost. B1 was instead retrained and B2 run on cloud GPU on
2026-12-30 (Section 4.9); those prediction files are verified
locally, while the full output archives remain in private archive storage (Section 8).

## 4. Findings

### 4.1 VQA-RAD: LoRA helps, mostly answer distribution and convention

Zero-shot plain: closed 0.739, open recall 0.299, overall 0.564.
The closed number already clears LLaVA-1.5 zero-shot (0.651); the
open-recall gap is the problem. Post-LoRA plain: closed 0.798
(+5.9), open recall 0.384 (+8.5), overall 0.634 (+7.0). Closed
remains 4.4 points below LLaVA-Med 7B (0.842) and open recall well
below it (0.384 vs 0.615) — expected at 1,608 training QA against a
model fine-tuned on orders of magnitude more medical instruction data.

Training was not clean, and the record says so: batch 4x4 OOMed at
step 0; batch 2x8 OOMed deterministically at step 101 in both of the
first two legs (cross_entropy allocating 3.62 GiB at an
epoch-boundary large batch, identical memory figures both times);
the final leg at batch 1x16 completed. Effective batch stayed 16
throughout. Because checkpoints were saved with
`save_only_model: true`, there was no optimizer state to resume from:
legs 2-3 were adapter-only continuations with restarted optimizer
and LR schedule (`resume_mode: adapter_only_scheduler_reset`), not
true resumes. Final eval_loss 1.0203.

### 4.2 Format constraint: neutral on VQA-RAD, harmful on SLAKE

This is the cleanest negative result in the study. On VQA-RAD the
format prompt changed nothing (overall 0.564 -> 0.563, CIs fully
overlapping), which rules out answer formatting as the zero-shot
bottleneck and means the LoRA gain cannot be dismissed as format
learning. On SLAKE the same constraint cost 4.4 overall points
(0.585 -> 0.541) and 8.6 open-recall points, and collapsed the
Color category from 0.324 to 0.029 (n=34) — the constraint actively
damaged a category the model could otherwise answer. After LoRA
training, SLAKE Color reached 0.912 under the plain prompt, so the
collapse was a prompt artifact, not a perception limit. Prompt
constraints are not free, and their sign flips across datasets;
plain prompting is fixed for all subsequent runs.

### 4.3 The source.jpg data bug (caught before it contaminated results)

Every SLAKE image is named `source.jpg`, distinguished only by its
parent folder (`imgs/xmlabNNN/source.jpg`). The first version of the
conversion script indexed images by basename, silently collapsing
all SLAKE records onto a single image. The conversion report showed
images=1 per split, which caught it before any SLAKE baseline or
training ran. The fix preserves the parent folder in image
references, indexes by full relative path, resolves by exact then
unique-suffix match with a hard error on ambiguity, flattens copied
names to `xmlabNNN_source.jpg`, and asserts a bidirectional
source/destination mapping with file-size verification and a
distinct-image count check. Verified after the fix: 450 / 96 / 96
distinct images in train / val / test, with regression tests
(`test_convert_data.py`) covering same-basename distinct images,
ambiguous-basename abort, and flattening-collision abort. No
reported number was produced from the collapsed conversion. The
lesson generalizes: a conversion report that prints distinct-image
counts per split is a one-line guard against a silent,
result-destroying data bug.

### 4.4 B0 resolution probe: resolution is not the bottleneck

Eval-only zero-shot probe on SLAKE, plain prompt, three
`image_max_pixels` tiers:

| Tier | Closed | Open recall | Overall | Yes-gap | Color |
|---|---|---|---|---|---|
| 262144 | 0.692 | 0.488 | 0.568 | -0.005 | 0.529 |
| 589824 | 0.688 | 0.497 | 0.577 | -0.022 | 0.588 |
| 1048576 | 0.685 | 0.506 | 0.581 | -0.014 | 0.559 |

Quadrupling pixel budget buys +1.3 overall points with fully
overlapping CIs; closed accuracy slightly declines; Color peaks at
the middle tier; Position is flat at ~0.52 across tiers. The low
tier (262144) loses only 0.9 points against 589824 and runs ~30%
faster, so it remains a viable cost-saving tier, but high-resolution
training is not justified as a default. Training and eval resolution
are locked at 589824.

A protocol correction came out of B0: earlier baselines were
evaluated at the processor's default resolution because the eval
script had no resolution parameter. It now takes
`--image-max-pixels` and records it in the metrics JSON. The
VQA-RAD anchor at locked 589824 is overall 0.555 (closed 0.732,
open recall 0.282), within CI of the archived default-resolution
baseline (0.564) — locking resolution costs essentially nothing,
but the two numbers are not bit-exact reruns of each other and are
labeled accordingly.

Yes-bias is dataset-specific, not resolution-driven: VQA-RAD
Yes-gap is +0.052 (predicted-yes exceeds gold), SLAKE is ~0 to
-0.02 at every tier.

### 4.5 B1 SLAKE frozen LoRA: the strong control

924 steps, 5.84 h training wall time, eval_loss by epoch
0.176 / 0.138 / 0.145 (the epoch-3 uptick is an early overfitting
signal; epoch-2 vs epoch-3 checkpoint comparison is built into B2).

SLAKE test: closed 0.858, open recall 0.819, open exact 0.758,
overall 0.834. Aggregate difference vs the locked-resolution
zero-shot overall (0.577, Section 4.4): +25.7 points — far above
the pre-registered +2-point win bar. No paired CI is retained for
this contrast: the per-item zero-shot predictions needed to
recompute one were not persisted, and an earlier +26.3-point
paired figure matched neither the locked-resolution baseline
(+25.7) nor the processor-default baseline 0.585 (+24.9), so it
and its CI are withdrawn. Category highlights: Color 0.912
(zero-shot plain 0.324 in
the Session A baseline, 0.588 at locked 589824 in B0), Position
0.713, KG 0.892, Plane 1.000, Yes-gap -0.002 (effectively zero).
Against published LLaVA-Med 7B on SLAKE (closed 0.853, open
0.831), a 3B model with frozen vision and rank-16 LoRA on 4,918 QA
pairs matches closed accuracy and lands within ~1 point on open
recall. That comparison carries the usual caveats (different
training data scale and mix, possible pretraining contamination,
Section 7), but it is the headline result of the study.

### 4.6 Cross-dataset transfer degrades

The SLAKE-trained adapter evaluated on VQA-RAD scores overall
0.519, 3.6 points below the VQA-RAD zero-shot anchor (0.555 at
locked resolution; 0.519 - 0.555 = -0.036). No paired CI is
retained for this contrast. Single-dataset LoRA
learns that dataset's answer distribution strongly enough to hurt
elsewhere. Cross-eval numbers are reported as transfer diagnostics,
never as headline claims, and each dataset gets its own adapter for
its own test set.

### 4.7 Error taxonomy: what LoRA did and did not fix

All 144 VQA-RAD open-question errors from the zero-shot plain
baseline (recall < 1 or exact-match fail, of 179 open questions)
were classified by hand into five classes, then recounted after
LoRA (heuristic classification, pending judge review; before =
errors by construction, after = still scoring < 1):

| Class | Before | After LoRA | Reading |
|---|---|---|---|
| Lexical false negatives | 12 | 9 | Metric artifact: synonyms/abbreviations scored wrong (`axial` -> `Transverse`, `one` -> `1`, `ct` -> `CT Scan`) |
| Left/right confusion | 43 | 36 | Largest true-error pattern; partly radiological display convention |
| Finding priors | 50 | 49 | Default answers under uncertainty; essentially unmoved |
| Small / subtle lesion misses | 35 | 31 | Only class where resolution is a plausible lever |
| Ambiguous / noisy gold | 4 | 4 | Reference itself debatable; caps achievable score |

The locked 144-error slice improved from primary score 0.128 to
0.231, with 19/144 becoming exact matches. The pattern is
consistent: LoRA learned answer distribution and part of the
left/right convention; finding priors (pleural effusion and
pneumonia as default answers, pneumoperitoneum Yes-bias on 3 of 4
gold-no questions) barely moved. That unmoved class is the target
of the projector-unfreeze ablation. Per-index examples are not redistributed;
aggregate counts are in the table above.

A dual-track evaluation was built to separate metric artifacts
from model errors — strict lexical (headline, LLaVA-Med protocol),
deterministic synonym normalization (`normalize_medical.py`,
conservative table: no left/right or finding merging), and an
LLM-as-a-Judge semantic track (`llm_judge.py`, fixed rubric,
answer-equivalence only, no image). On VQA-RAD neither track could be run: those predictions were
lost before re-scoring, so VQA-RAD dual-track numbers do not
exist and are not estimated anywhere in this report. Both tracks
were later run on the SLAKE B1/B2 cloud GPU predictions
(Section 4.9).

### 4.8 B4 projector unfreezing on VQA-RAD: priors unmoved, overfitting

B4 ran ahead of B2 (2026-12-27 night, using remaining quota before
the reset): identical to the VQA-RAD main run except the multimodal
projector was unfrozen (`additional_target: merger`,
`freeze_multi_modal_projector: false`, vision tower frozen).
Trainable parameters: merger 36,708,608 + LoRA 29,933,568 =
66,642,176, with merger gradients verified on a real sample
(gradient norm 10.275; vision-tower gradient parameters 0). 303
steps in a single leg at 25.2 s/it, plain prompt, locked 589824.

VQA-RAD test (n=451): closed 0.776, open recall 0.365, open exact
0.268, overall 0.613, 95% CI [0.571, 0.657]. That is +5.8 points
over the B0 zero-shot anchor (0.555) but below the archived frozen
LoRA overall (0.634, processor-default resolution — comparison
carries the resolution note), so the pre-registered win bar
(overall >= 0.664) was not met. The watchpoints moved the wrong
way: Yes-gap widened to +0.087 (gold-yes accuracy 0.839, n=81;
gold-no accuracy 0.752, n=133; predicted-yes rate 0.526 vs gold
0.470), against +0.052 for the B0 anchor. Categories: PRES 0.693,
ABN 0.526, POS 0.366 — position and abnormality essentially where
the frozen runs left them.

Validation eval_loss rose monotonically across epochs
(0.815 -> 0.892 -> 1.031) while training loss fell: textbook
overfitting. Epoch 1 was best on validation, so per the registered
rule no epoch-2-checkpoint test eval was run. The 144-error class
recount remains pending: the B0 anchor predictions were not
restorable from the attached notebook input, so no paired CI and
no finding-prior recount exist for B4 yet.

Mechanism: at 1,608 training QA, unfreezing 36.7M projector
parameters mostly adds capacity to fit the answer distribution,
amplifying the finding/yes prior instead of improving perception.
The unmoved class stayed unmoved, and the extra parameters were
spent on memorization. This does not by itself prove projector
unfreezing is harmful at larger data scale — SLAKE has ~3x the
training QA — which is exactly what B2 tests (Section 5).

### 4.9 B2 projector unfreezing on SLAKE: no collapse, no win

B2 ran ahead of the planned 2027-01-02 Kaggle rebuild: B1 was
retrained and B2 run in parallel on cloud GPU on 2026-12-30
(A10G 24 GB, fp16, 1x16,
589824, plain, 924 steps each; single variable
`freeze_multi_modal_projector: false` +
`additional_target: merger`). Prediction files (1,061 rows each)
were downloaded and re-scored locally; local scores match the
in-job aggregates. The full output archives remain in private archive storage;
adapter/archive sha256 and trainer eval_loss were not collected
locally, so the eval_loss stop rule cannot be evaluated from
local artifacts and is not claimed either way.

The B1 rerun overall matched the archived Kaggle B1 overall
(category-level values differed, e.g. KG; overall agreement only,
not exact reproduction):
0.8340 vs 0.834 (closed 0.8534, open recall 0.8216, open exact
0.7581, Yes-gap -0.0028), inside the +-1-point reproduction gate.
The rerun is therefore a valid same-protocol control for B2.

B2 scored overall 0.8466 (closed 0.8678, open recall 0.8329,
open exact 0.7736). Paired delta vs the B1 rerun: +0.0126,
95% CI [-0.0019, +0.0280]; McNemar on closed questions
(B1-only 10, B2-only 16, p=0.3269); Yes-gap -0.0113
[CI -0.0451, +0.0254]. Against the pre-registered win bar
(+2 points, CI excluding 0, Color >= 0.20) the verdict is
**NO WIN**: the gain is below the practical bar and the CI
includes 0. Color passed at 1.0000 (B1 rerun 0.9412, n=34).

The mechanistic reading is the point of the run. Every B4 harm
signal is absent at SLAKE scale: no overall regression, no
Yes-gap widening (-0.011 vs B4 +0.087), and nearly every
category is small-positive (Color +0.059, Quantity +0.058,
Modality +0.028, KG +0.020, Position +0.009, Abnormality
+0.005, Organ +0.004; Plane and Size flat; only Shape, n=7,
down one question). Position remains the weak category
(0.7428) and Abnormality barely moved (+0.005), so finding
priors are still not measurably moved — but they are no longer
amplified. Read with B4, the contrast is consistent with a data-scale
account — 36.7M unfrozen projector parameters overfit 1,608 QA
and are merely unhelpful-to-slightly-positive at 4,918 QA —
but that mechanism is a hypothesis, not established: dataset,
training-set size, and task mix all differ between the runs.
Frozen LoRA remains the recommended recipe at this scale, and
B5 (vision-tower unfreezing) stays cut: a NO WIN gives no
contrary signal strong enough to reopen it.

Dual-track scoring on the cloud GPU predictions: the normalized
track flips exactly zero verdicts on both runs (overall delta
+0.0000; `results/dual_b{1,2}.json`), so synonym-table
lexical false negatives are absent after plain-prompt LoRA
training. The semantic-judge track (gemini-3.5-flash-lite,
rubric v1, 645 open per run) completed 2026-12-31: semantic
accuracy (partial = 0.5) B1 0.8047 [0.7767, 0.8341], B2 0.8194
[0.7915, 0.8473]; verdicts B1 {501, 36, 108}, B2 {509, 39, 97};
paired diff +0.0147, 95% CI [-0.0023, +0.0326] includes 0,
correct-only McNemar p=0.256. Exact-input dedupe protocol:
identical (question, gold, prediction) share one verdict
(150 unique calls, 561 provenance-tagged reuse entries, original
482 cache entries preserved). Judge numbers are reported
alongside strict, never instead of it; NO WIN unchanged. Judge
limitations: single judge model, no human-adjudicated validation
sample, stochastic verdicts across calls (exact-input reuse is a
stated protocol choice). Full filled tables: `RESULTS.md`.


## 5. Pre-registered next steps and gating decisions (2026-12-28)

Decision rules were registered before B1 ran (`ABLATION_PLAN.md`).
B4 ran first (quota timing) and failed; the gating decisions below
were taken on 2026-12-28 under those rules:

- A contrast wins if overall plain improves >= 2 points on SLAKE
  (n=1061) or >= 3 points on VQA-RAD (n=451) over its control,
  paired bootstrap CI on the difference excludes 0, the watchpoint
  moves the right way, and SLAKE Color does not collapse below
  0.20. Inside-CI differences are reported as no difference.
- **B2: SLAKE projector unfrozen.** Single variable vs B1:
  `freeze_multi_modal_projector: false` +
  `additional_target: merger`; everything else identical (1x16,
  eval batch 1, 589824, plain). Watchpoints: Position (B1 0.713)
  and finding-prior analogue, epoch-2 vs epoch-3 eval_loss with
  both checkpoints evaluated if epoch 2 is best on validation,
  Color guardrail >= 0.20 (target 0.85+). B1's ceiling is already
  high (overall 0.834, Plane 1.000, Yes-gap -0.002), so B2 is a
  mechanistic test — can cross-modal alignment move priors — not
  a leaderboard run.
- **B4: done, failed** (Section 4.8). The locked-144 recount is
  still pending regeneration of the slice/predictions.
- **B5 (vision-tower unfreezing): cut / suspended.** If the smaller
  36.7M-parameter projector already overfits at 1,608 QA, unfreezing
  the ViT at that scale will overfit harder. B5 is not run unless
  B2 produces a contrary signal strong enough to reopen the
  question, which is not expected.
- **B2 expectations lowered.** B2 remains worth one run as the
  data-scale control: SLAKE's 4,918 training QA (~3x VQA-RAD)
  separate "unfrozen projector parameters are harmful" from
  "1,608 QA is too little data for 36.7M extra parameters." Prior
  expectation after B4 is neutral-to-negative; the run is a
  mechanistic test, not a leaderboard attempt.
- **Stop rule for B2:** if B2 validation eval_loss shows the same
  epoch-over-epoch rise as B4 (and B1's mild 0.138 -> 0.145
  uptick), visual-side unfreezing stops there. The main line pivots
  back to frozen LoRA plus data scale / class balancing, and to
  completing the normalized + semantic-judge dual-track evaluation
  on regenerated predictions.
- B3 (resolution training tier) is deprioritized by the B0 result;
  if run, it is the low tier (262144) as a cost-saving claim.

Scheduling constraint as registered on 2026-12-28 (superseded:
B1/B2 instead ran on cloud GPU on 2026-12-30, Section 4.9),
stated plainly: Kaggle GPU quota
(~30 h/week; measured T4x2 deduction ~1.5 quota-minutes per wall
minute, ruling out a clean 2x) left ~6 h after B1 — enough for B4
(~2.4 h training) but not B2 (~5.9 h). B2 waits for the 2027-01-02
quota reset and runs at the original 1x16 single-GPU geometry
rather than switching to DDP, to keep the B1 contrast clean.

## 6. Cost ledger (summary)

| Run | GPU wall time | Notes |
|---|---|---|
| VQA-RAD baselines (plain+format) | ~1.4 h | 2,475 s + 2,503 s eval |
| VQA-RAD LoRA (3 legs) | ~2.5 h train | two deterministic OOMs; adapter-only continuations |
| SLAKE baselines (plain+format) | ~0.5 h | 917 s + 933 s eval |
| B0 resolution probe (4 evals) | ~0.6 h eval | plus one kernel death and rebuild |
| B1 SLAKE LoRA | 5.84 h train | 924 steps, ~20.7 s/it; evals ~0.2 h |
| B4 VQA-RAD projector unfrozen | ~2.1 h train | 303 steps, 25.2 s/it, single leg; session 2.7 h wall incl. rebuild/eval/archive |

Every run records a `cost_ledger.json` with `resume_mode`,
`save_only_model`, per-leg batch geometry with reasons for changes,
and an `archived_baseline_note` whenever comparison numbers come
from archived outputs instead of same-session artifacts.

## 7. Limitations

- **Provenance gaps** (Section 8): VQA-RAD LoRA adapter/predictions
  lost; B0/B1/B4 tar artifacts were not persisted via Kaggle Quick
  Save (summaries/sha256 persisted in cell outputs only). The
  B1/B2 paired comparison instead uses the 2026-12-30 cloud GPU
  reruns, whose prediction files are verified locally; their full
  archives remain in private archive storage and adapter sha256 / trainer eval_loss
  were not collected locally. Numbers are labeled by what backs
  them.
- **Pretraining contamination**: Qwen2.5-VL pretraining may include
  VQA-RAD/SLAKE images or QA pairs. Zero-shot strength and the
  SLAKE result should be read with that caveat; cross-dataset
  degradation argues against pure memorization but does not rule
  contamination out.
- **Split leakage (VQA-RAD)**: the official split is question-level,
  so images appear in both train and test with different questions.
  Reported for comparability with published numbers; an
  image-disjoint split would be stricter and lower.
- **Small test sets**: VQA-RAD n=451 gives roughly +/-4.5-point
  CIs; rank-order claims against published models need that
  treatment. SLAKE Color is n=34; its swings are large-CI by
  construction.
- **Answer-distribution learning**: closed-question gains partly
  reflect yes/no prior calibration. Yes-gap reporting and the
  majority-class floor (VQA-RAD closed 0.498) guard the
  interpretation, but perception vs prior is not fully separable
  with these metrics.
- **Single seed, single precision**: all runs fp16, one seed
  (Kaggle T4; cloud GPU A10G for the B1 rerun and B2).
  No seed variance estimate exists yet.
- **Heuristic error classes**: five-class counts are hand/heuristic
  classification, not judge-verified.
- **Judge track**: single judge model (gemini-3.5-flash-lite,
  rubric v1), no human-adjudicated validation sample, stochastic
  verdicts; exact-input dedupe reuse is a stated protocol choice.
  Supplementary only; strict lexical is the headline.
- **Not a clinical tool**: benchmark adaptation study only. No
  diagnostic claims.

## 8. Provenance

- VQA-RAD zero-shot and post-LoRA numbers: archived notebook cell
  outputs from 2026-12-26/27. The session filesystem was wiped;
  adapter, predictions, metrics files, cost ledger, and bad-case
  slice were not retained. These numbers cannot be re-scored until
  a rerun regenerates predictions.
- SLAKE Session A baselines: metrics and first-30 predictions in
  the run record; the archive tar was lost with its session.
- B0/B1/B4: summaries, metrics, and sha256 printed in cell outputs
  are persisted, but the tar artifacts are not. A read-only audit
  on 2026-12-28 found all six Kaggle Quick Save versions (B0, B1,
  B2-preflight, B4) show 0 output files: Quick Save persisted the
  notebook and cell outputs, not `the session working directory` files. The
  predictions/adapter file bodies of `b0_results_all.tar.gz`,
  `b1_results_all.tar.gz`, and the B4 archive (251 MB at run end,
  `resume_mode: fresh_single_leg`) are therefore lost with their
  sessions; the numbers above stand as archived cell outputs.
  GPU quota remaining at the audit was 3h17m (UI reading,
  2026-12-28).
- B1 rerun / B2 (2026-12-30): cloud GPU jobs B1 cloud run (A10G 24 GB) and
  B2 cloud run (A10G 24 GB), run in
  parallel, superseding the planned 2027-01-02 Kaggle rebuild.
  Prediction files downloaded and verified locally (1,061 lines
  each; sha256 B1 54397034...a390, B2 c5f9641e...319f; local
  re-score matches in-job aggregates; paired verdict in
  `results/b1_vs_b2_verdict.json`). Full output
  archives (~2 GB each) remain in private archive storage; adapter/archive sha256,
  trainer eval_loss, and cost ledger were not collected locally.
  B1 rerun overall matched the archived Kaggle value
  (0.8340 vs 0.834; category-level values differed).
- Normalized-track numbers exist for the cloud GPU B1/B2 runs
  (delta exactly +0.0000 on both; Section 4.9). Judge track
  completed 2026-12-31 (B1 0.8047, B2 0.8194, paired CI includes
  0; exact-input dedupe protocol, Section 4.9).
- `archive_results.py` (manifest with per-file sha256 and ledger
  provenance, printed archive sha256) is the required end-of-run
  step for every future run; it was built after the VQA-RAD loss
  and is mandatory in the B2 checklist. Hard rule after the
  Quick Save audit: any artifact larger than a few tens of MB, or
  anything that feeds `stats_compare.py`, must be written to a
  private Kaggle Dataset (or produced via Save & Run All) in the
  same session it is created. Quick Save must never be relied on
  to capture output files.
