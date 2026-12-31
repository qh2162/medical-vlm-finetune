# ROI Crop Probe Closeout

Author: Qiao Huang. Date: 2026-12-31.

The ROI probe asked whether giving the frozen B1 model a better
view — localize the region a question targets, crop it, and answer
from the crop — improves SLAKE answers. On a 50-question
validation probe it did the opposite: the predicted ROI crop
scored below both the full image and a size-matched random crop.
The line is closed as an unfavorable feasibility result; the full
ROI evaluation is deferred.

## Design

- 50 SLAKE **validation** questions, seed 42, stratified by
  answer type and category (19 closed, 31 open). B1 frozen LoRA
  adapter on Qwen2.5-VL-3B-Instruct. No test data used.
- Arms, same answering prompt and greedy decoding:
  - **A0** full image (1 model call/question).
  - **A1** random crop, width/height matched to the A2 predicted
    box, seeded per question (1 call/question). This control
    separates "any crop" from "the right crop".
  - **A2** model-predicted ROI crop with 0.15 padding and square
    expansion, answered from the crop only, no full-image context
    (2 calls/question: localize, then answer).
- Fallback: an unparseable box or a raw box covering more than
  90% of the image falls back to answering from the full image.
- Overall is the mean per-question primary score (closed: exact
  match; open: token recall), so arm overalls need not be counts
  over 50 — A0's 0.8333 is a score sum of about 41.67/50 including
  partial open credit.

## Results

| Arm | Overall | Closed (n=19) | Open recall (n=31) | Open exact | Fallback | Mean calls |
|---|---|---|---|---|---|---|
| A0 full image | 0.8333 | 0.7895 | 0.8602 | 0.8387 | — | 1.0 |
| A1 random crop | 0.6800 | 0.5789 | 0.7419 | 0.6774 | — | 1.0 |
| A2 predicted ROI crop | 0.5400 | 0.4737 | 0.5806 | 0.5806 | 1/50 (parse failure) | 2.0 |

Descriptive deltas: A1-A0 = -0.1533, A2-A0 = -0.2933,
A2-A1 = -0.1400. Category counts sum to 50 in each arm; per-arm
category scores are in
[`results/roi_probe_summary.json`](results/roi_probe_summary.json).
Position questions (n=8), the slice cropping was most hoped to
help, also regressed: A0 0.7083, A1 0.6250, A2 0.3750.

## Interpretation limits

- **Parse success is not localization accuracy.** The A2 fallback
  rate was 1/50 (2%, one unparseable box), far under the
  registered 30% grounding-failure threshold — but that certifies
  only that the model emits four plausible numbers in range.
  SLAKE has no bounding-box annotations, so whether boxes land on
  the queried structure was not measured. No localization claim
  is made.
- **What A2 < A1 says.** A1 controls for crop size, padding,
  square expansion, and crop-only answering; the remaining
  difference is box position. If predicted boxes were merely
  uninformative, A2 would match A1 in expectation. Scoring 14
  points below random placement suggests the boxes are
  systematically worse than chance placement for answering —
  off-target, too tight on a sub-part, or tracking a prior rather
  than the finding — subject to the n=50 caveat below. (Border
  clamping and square expansion mean actual A1/A2 cropped areas
  can differ somewhat despite matched raw sizes.)
- **What A1 < A0 says.** Cropping itself costs about 15 points
  even at matched sizes, before localization quality enters.
  Modality/Plane/Organ and Position questions need the global
  frame a crop destroys, and SLAKE is dominated by such
  questions.
- **n=50, feasibility only.** No significance claim is made.
  Paired tests would need per-item rows, which are not
  redistributed here. The probe was sized as a directional gate
  for whether a full ROI evaluation was worth running; at A2
  below A1, the answer is no. A0's 0.8333 on 50 validation items
  sitting next to B1's 0.8340 on 1,061 test items is
  coincidence-level agreement, not validation.

Ranked hypotheses (not mutually exclusive): crop context loss on
global questions; predicted boxes systematically off-target (the
localize prompt is out of distribution for a model fine-tuned for
short answers); coordinate-convention mismatch in otherwise
parseable boxes; crop domain shift (small crops upscaled and
differently framed than the full images seen in fine-tuning);
small-sample noise.

## Decision

Unfavorable feasibility. The registered pipeline — predicted box,
0.15 padding, crop-only answer — loses to the full image by about
29 points and to a random crop by 14 points, at twice the model
calls. The full ROI evaluation and the combined GRPO+ROI arm are
deferred. No padding sweep or prompt revision is pursued as a
rescue; those would be new variants, and nothing here suggests a
crop-only variant closes a 29-point gap.

Reopen conditions (any one, with its own pre-registration):
offline box-overlay inspection showing boxes actually on target
(indicting crop-only answering specifically, motivating a
dual-view variant); a classical-CV/hybrid ROI source registered as
its own probe; or a dataset with real bounding-box annotations
that makes localization accuracy measurable. Absent those, the
finding stands: local-resolution cropping does not help this
policy on SLAKE, and the error mass is not perception-local in a
way a predicted-box crop can reach.
