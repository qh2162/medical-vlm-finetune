# GRPO C1 Closeout

Author: Qiao Huang. Date: 2026-12-31.

C1 asked whether GRPO post-training from the B1 frozen-LoRA
checkpoint, against a verifiable reward (normalized exact match /
token recall with an asymmetric false-"yes" penalty, no learned
reward model), could improve SLAKE overall beyond the
pre-registered bar. It did not, for the checkpoint that was
evaluated, and training itself stopped prematurely. Both facts are
reported plainly below.

## Protocol as run

- Base: Qwen2.5-VL-3B-Instruct with the B1 frozen-vision LoRA
  adapter as the starting policy. LoRA-only updates.
- Reward: verifiable answer reward as above; 4 prompt groups of
  8 completions per optimizer step (32 completions/step), pool of
  320 train prompts, one pass planned over 80 steps.
- Checkpoint selection on a 300-item validation dev set at steps
  0/20/40/60/80 (best dev overall, ties to the earlier step);
  test data loaded only after selection. Selection/tuning used
  train/validation data only.
- Pre-registered WIN criteria (all required): candidate overall
  >= 0.8540 (B1 0.8340 + 0.02), paired delta >= +0.02, paired 95%
  CI lower bound > 0, and all guardrails passing (Yes-gap
  worsening <= 0.02, Color >= 0.85, Position regression <= 0.02,
  open exact-match regression <= 0.01, mean answer length in
  [1.0, 2.5] tokens, empty-answer rate <= 0.01).
- Pre-registered stop rules included per-step checks on loss,
  gradient norm, clip fraction, zero-reward-variance fraction
  (rolling mean), entropy, completion length, and dev scores.

### Beta=0 amendment

The original design used a KL penalty (beta=0.04) to a reference
policy intended to be frozen B1. A smoke run showed the reference
path in the training stack disabled the LoRA adapter, making the
reference the base model rather than B1; the KL term therefore
measured SFT drift, not GRPO drift, with per-step KL values up to
9.19e6 and gradient norms up to 9.57e7. The protocol was amended
before the full run: **beta=0.0 exactly, no reference model, no KL
term**, with drift constrained by ratio clipping (epsilon 0.2),
learning rate 1e-5, and LoRA-only updates. A revised smoke run
passed 13/13 strengthened checks (loss, gradient norm, clip
fraction, reward variance, optimizer integrity, fresh-process
reload). An absent KL metric under beta=0 is not evidence of zero
policy drift. The full run used trainer beta 0.0 with no reference
model, as designed.

## Early stop: training prematurely stopped, evaluation completed

Training stopped at **step 21 of 80** under the stop rule
`grad_norm 0.0 outside (0, 1000.0]`. Checkpoint selection and the
final test evaluation then completed as designed: the step-20
checkpoint was selected (dev 0.8931 vs B1 step-0 dev 0.8889;
step-21 dev also 0.8931, tie broken to the earlier step), and the
final evaluation ran on the full SLAKE test split (n=1,061).

### Root cause (confirmed from run diagnostics)

Step 21 was a zero-signal batch, not an optimizer failure:

- All 4 prompt groups at step 21 had zero reward variance
  (`frac_reward_zero_std = 1.0`); the last 4 reward groups each
  had a single distinct completion and reward standard deviation
  0.0 (group rewards 1.0, 1.0, 0.25, 0.0 — a mix of uniformly
  correct, partially credited, and uniformly wrong groups, so
  this was not simple reward saturation).
- With zero reward variance in every group, all advantages were
  0.0 (mean/std/min/max over 32 completions), loss was 0.0, and
  the gradient norm was exactly 0.0. The logged gradient norm is
  pre-clip, so clipping, accumulation, or learning rate cannot
  manufacture a 0.0.
- Steps 1-20 were numerically healthy (gradient norms
  0.82-10.17, clip fraction 0 throughout), optimizer state
  remained finite, and the LoRA parameters moved over the run
  (absolute-sum delta 28.71).

The stop was a **protocol defect**: the gradient rule halted the
run immediately on a single step with grad_norm <= 0, a lower
bound inherited from a smoke-run acceptance gate. A single
zero-variance batch of 4 prompts contributes no update signal and
should have been logged and skipped; sustained saturation was
already covered by the separate rolling zero-variance rule, which
the single-step clause short-circuited. No unit test covered
grad_norm = 0. Fixing the clause is a protocol change for a new
variant; it does not retroactively change this run's
pre-registered verdict.

## Results

Overall is the mean per-question primary score (closed questions:
exact match; open questions: token recall), not a count of
correct answers.

| Metric | B1 | C1 candidate (step 20) |
|---|---|---|
| Overall (n=1,061) | 0.8340 | 0.8334 |
| Closed accuracy (n=416) | 0.8534 | 0.8510 |
| Open token recall (n=645) | 0.8216 | 0.8221 |
| Open exact match (n=645) | 0.7581 | 0.7550 |
| Yes-gap (n=355) | -0.0028 | -0.0085 |
| Color (n=34) | 1.0000 | 0.9118 |
| Position (n=186) | 0.7343 | 0.7392 |
| Mean answer length (tokens) | — | 1.42 |
| Empty-answer rate | — | 0.0 |

- Paired delta **-0.0006**, paired 95% CI **[-0.0089, +0.0073]**.
  The delta is about -0.64 primary-score points in total across
  1,061 questions — effectively a tie, and about 21.9 points
  short of the 0.8540 WIN bar. This is not a near miss.
- McNemar (closed): B1-only correct 5, candidate-only correct 4,
  exact p=1.0.
- All six guardrails passed (Yes-gap worsening 0.0057, Color
  0.9118, Position +0.0049 vs B1, open-exact regression 0.0031,
  mean length 1.42, empty rate 0).
- **Verdict: NO WIN.** The overall, delta, and CI-excludes-zero
  criteria each fail independently; guardrails do not rescue the
  verdict.

Aggregate record: [`results/grpo_c1_verdict.json`](results/grpo_c1_verdict.json).

## Interpretation limits

- **Not a fair test of the full 80-step protocol.** The evaluated
  checkpoint is from step 20, one quarter of the registered
  schedule, with the cosine learning-rate schedule still near
  peak. The result shows that 20 steps of this configuration did
  not move SLAKE test overall beyond noise; it does not estimate
  what the full protocol would have scored, and no claim is made
  in either direction.
- **Test-split reuse.** The SLAKE test split had already been
  used for the B1/B2 contrasts. C1 is a follow-on comparison
  against B1 on a previously used benchmark, not an untouched
  confirmatory test.
- Dev selection noise at n=300 is roughly 2 points, so the
  step-20 vs step-21 dev tie carries no signal.
- The paired CI is taken from the run's verdict record; per-item
  predictions are not redistributed here (see
  [`README.md`](README.md) provenance notes).

## Decision

GRPO is deferred, not extended from this run. A retry requires a
new pre-registration that at minimum: removes grad_norm <= 0 from
the immediate-stop rule (keeping non-finite and explosion checks)
with a unit test for the zero case, relies on the rolling
zero-variance rule for saturation, and reduces the zero-variance
rate (more prompts per step and/or a measured-difficulty pool).
B1 frozen LoRA remains the recommended checkpoint.
