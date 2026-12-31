# Medical VQA Follow-up Closeout: GRPO (C1) and ROI Probe

Author: Qiao Huang. Date: 2026-12-31.

This directory closes out two follow-up arms run after the B-series
LoRA ablations in [`../REPORT.md`](../REPORT.md). Both arms were
pre-registered with explicit win criteria, both failed to clear
them, and both are deferred. The B-series conclusion is unchanged:
**B1 frozen-vision LoRA (SLAKE overall 0.8340, n=1,061) remains the
recommended configuration.** Projector unfreezing (B2, 0.8466,
paired delta +0.0126, 95% CI [-0.0019, +0.0280]) was already
NO WIN against its pre-registered +2-point bar.

| Arm | Result | Decision |
|---|---|---|
| C1 GRPO from B1 (beta=0) | Candidate 0.8334 vs B1 0.8340, delta -0.0006, paired 95% CI [-0.0089, +0.0073], n=1,061 | **NO WIN** for the evaluated checkpoint; training stopped prematurely at step 21/80, so this is not a fair test of the full 80-step protocol |
| ROI crop probe (validation, n=50) | A0 full image 0.8333 / A1 size-matched random crop 0.6800 / A2 predicted ROI crop 0.5400; A2 fallback 1/50 | **Unfavorable feasibility**; no localization claim; full ROI evaluation deferred |
| Judge track (supplementary) | B1 0.8047, B2 0.8194, paired +0.0147, CI includes 0 | Supplementary only, unchanged; primary verdicts stand |

Detail documents:

- [`GRPO_C1.md`](GRPO_C1.md) — protocol, beta=0 amendment,
  zero-gradient early stop and its confirmed root cause, results,
  guardrails, and interpretation limits.
- [`ROI_PROBE.md`](ROI_PROBE.md) — probe design, arm results,
  fallback behavior, and why parse success is not localization
  accuracy.
- [`results/grpo_c1_verdict.json`](results/grpo_c1_verdict.json) —
  aggregate C1 verdict (overall, delta, paired CI, guardrails,
  category scores).
- [`results/roi_probe_summary.json`](results/roi_probe_summary.json)
  — aggregate ROI probe summary by arm and category.

## Wording rules

Three distinctions are kept throughout these documents:

1. **Training was prematurely stopped; evaluation was completed**
   (C1). Training ran 21 of 80 pre-registered steps and was halted
   by a stop rule. Checkpoint selection on dev data and the final
   test evaluation then ran to completion as designed for a stopped
   run.
2. **NO WIN is exact for the checkpoint that was evaluated**, and
   is reported without softening. It does not estimate what the
   full 80-step protocol would have scored, in either direction.
3. **Parse success is not localization accuracy** (ROI). A 98%
   box-parse rate certifies output format compliance only; SLAKE
   has no bounding-box annotations, so box placement quality was
   not measured directly. The predicted crop scoring below the
   random-crop control is the available localization-quality
   signal, and it is negative.

No claim of GRPO performance improvement or validated autonomous
localization is made anywhere in this closeout.

## Provenance and exclusions

- Aggregate results only. No per-item predictions, judged records,
  dataset images or QA pairs, model weights, or checkpoints are
  included, consistent with the data-license posture in
  [`../README.md`](../README.md).
- C1 overall recomputes from its closed (0.8510, n=416) and open
  token-recall (0.8221, n=645) components; category counts sum to
  1,061. The paired CI and McNemar counts are taken from the run's
  verdict record and are internally consistent; they were not
  recomputed from per-item rows for this package because per-item
  predictions are not redistributed here.
- ROI arm overalls each recompute from closed (n=19) and open
  recall (n=31) components over n=50; category counts sum to 50.
  In `results/roi_probe_summary.json`, the run's local adapter path
  field was replaced with a generic description ("B1 frozen LoRA
  adapter"); no other value was changed.
- The SLAKE test split had already been used by the B-series
  contrasts, so the C1 test evaluation is a follow-on comparison
  against B1 on a previously used benchmark, not an untouched
  confirmatory test. Checkpoint selection and tuning used
  train/validation data only.
- B1 adapter provenance update: the B1 adapter archive contents
  were verified from a file listing with per-file sizes and
  sha256 values (46 files; `adapter_model.safetensors`
  119,809,088 bytes, sha256
  `bb5499420c57fce01de9133b132a14553e23c50eb52ecea2d64841af7a35fc6e`;
  1,512 keys, 0 merger keys, consistent with the frozen projector;
  LoRA r=16, alpha=32, dropout 0.05). The GRPO step-20 checkpoint's
  archive persistence has not been verified to the same standard
  and no such claim is made.
- Run code for the C1 and ROI arms is not included in this
  closeout; the documents describe the protocol, stop rules, and
  diagnostics in enough detail to audit the decisions, but they
  are not a reproduction package for those two arms.

## Decisions

- Additional GRPO training, the full ROI evaluation, and the
  combined GRPO+ROI arm are deferred. Any retry is a new variant
  requiring its own pre-registration (see `GRPO_C1.md` and
  `ROI_PROBE.md` for reopen conditions).
- The supplementary judge track is unchanged and does not alter
  any primary verdict.
