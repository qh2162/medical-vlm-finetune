# Session B Ablation Plan: Resolution vs Visual-Side Unfreezing

Author: Qiao Huang
Status as registered: B0, B1, and B4 complete (2026-12-27/28);
B2 scheduled with lowered expectations; B5 cut.
Outcome update (2026-12-31): B2 was run on 2026-12-30 against a
retrained B1 control and is a NO WIN (see RESULTS.md); B5 remains
cut. The plan text below is kept as registered.
All numbers below are either archived measurements or explicitly
labeled estimates. Outcomes are recorded in Section 6; the plan
text is kept as registered.

## 0. What Session A established (archived measurements)

| Run | Closed | Open recall | Overall | n |
|---|---|---|---|---|
| VQA-RAD zero-shot plain | 0.739 | 0.299 | 0.564 | 451 |
| VQA-RAD post-LoRA plain | 0.798 | 0.384 | 0.634 | 451 |
| SLAKE zero-shot plain | 0.697 | 0.512 | 0.585 | 1061 |
| SLAKE zero-shot format | 0.719 | 0.426 | 0.541 | 1061 |

- Format constraint: neutral on VQA-RAD, harmful on SLAKE
  (overall -4.4 pts; Color category 0.324 -> 0.029). **Plain prompt
  is fixed for every Session B run.** Format is not re-tested.
- VQA-RAD bad-case classes after LoRA (144 locked open errors,
  heuristic): lexical 12->9, left/right 43->36, **finding prior
  50->49 (unmoved)**, small lesion 35->31, gold noise 4->4.
- Yes-prior recurs cross-dataset: SLAKE "contain liver/heart?"
  gold-no answered Yes; VQA-RAD pneumoperitoneum gold-no answered
  Yes on 3/4. This is the perception/prior target.
- The VQA-RAD adapter and predictions were lost with the session;
  post-LoRA numbers are archived cell outputs (see
  REPORT.md provenance section). **There is no SLAKE LoRA run
  yet** — the frozen SLAKE main run is itself a required control,
  not an ablation.

## 1. Fixed protocol (every run, no exceptions)

- Prompt: plain only. Greedy decoding, max 16 new tokens, fp16,
  effective batch 16, per-device batch 1 x accumulation 16
  (4x4 OOMed at step 0; 2x8 OOMed deterministically at the epoch
  boundary in cross_entropy, 3.62 GiB alloc; 1x16 completed at
  ~29 s/it on VQA-RAD). Eval batch 1. `save_steps: 50`,
  `save_total_limit: 2`, `save_only_model: true`.
- **Eval resolution is now pinned**: `eval_zeroshot.py
  --image-max-pixels` (new flag) must equal the training
  `image_max_pixels` of the adapter being evaluated, and is
  recorded in the metrics JSON. Archived baselines were evaluated
  at the processor default (unrecorded), so the first Session B
  eval at 589824 is a new anchor, not a bit-exact rerun.
- Eval both datasets for every adapter (train SLAKE -> eval SLAKE
  + VQA-RAD; train VQA-RAD -> eval both). Cross-dataset numbers
  are transfer evidence and cost eval time only.
- Watchpoints computed from every predictions file, in addition to
  closed/open/overall with bootstrap CIs:
  1. **Yes-bias**: predicted-yes rate vs gold yes rate on closed
     questions, and false-Yes rate on gold-no. Report the gap,
     not just accuracy.
  2. **SLAKE Color category** (n=34): plain zero-shot 0.324; any
     run collapsing it toward the format-mode 0.029 is a red flag
     regardless of overall.
  3. **Finding-prior recount**: for VQA-RAD adapters, the locked
     144-error slice by class (needs the slice regenerated and
     archived this session); for SLAKE, default-answer frequency
     (most common open prediction share) as the analogue.
- **Archive after every run** before starting the next:
  `archive_results.py` (predictions, metrics, cost_ledger with
  `resume_mode` / batch geometry / `archived_baseline_note`),
  record sha256, and write the archive to a private Kaggle
  Dataset (or Save & Run All) in the same session. Quick Save
  does not capture output files (2026-12-28 audit: 0 files in
  all six versions; B0/B1/B4 tars lost). Sessions die idle;
  two were lost on 2026-12-26/27.

## 2. The two contrasts

### A. Resolution (small lesion / detail)

Tiers (image tokens at 28 px/token): 262144 (512^2, ~334 tok),
589824 (768^2, ~752 tok, main), 1048576 (1024^2, ~1337 tok).

- Train-time and eval-time resolution are different experiments.
  The clean design matches them (train tier = eval tier); changing
  only eval resolution on a 589824-trained adapter confounds
  perception gain with train/eval mismatch. **Chosen design:
  matched tiers**, preceded by a cheap eval-only zero-shot probe
  (Run B0) to check whether resolution moves zero-shot at all
  before paying for retraining. The probe is a ceiling check, not
  the ablation result.
- Memory: activations scale with token count; the cross_entropy
  logits block scales with sequence length x 151k vocab. Batch 1
  at 1048576 (~1337 image tokens) approaches the batch-2/589824
  geometry that OOMed. Mitigation pre-authorized: smoke-test the
  largest-image batch; if OOM, `gradient_checkpointing: true`
  (speed cost only, no semantic change) and record it.
  `cutoff_len` is raised to 1536 in the 1048576 configs — at 1024
  the image tokens alone would truncate training samples.
- Step time (estimates, verify in first 20 steps): 262144 ~0.6x,
  1048576 ~1.5-1.8x the 589824 step time.

### B. Visual-side unfreezing (prior / perception)

- **Projector**: `freeze_multi_modal_projector: false` +
  `additional_target: merger` (existing configs, geometry fixed
  to 1x16). One variable vs main. Hypothesis: cross-modal
  alignment is where finding priors (50->49) can move.
- **Vision tower** (second tier, only if projector shows signal):
  `freeze_vision_tower: false`, at lr 1e-4 (existing) and 5e-5
  (new configs). Caveat: LLaMA-Factory exposes no per-module LR
  in these configs, so the 5e-5 variant slows the whole run;
  attributing its effect to the vision tower alone requires the
  frozen lr5e5 run as its control. Watch for catastrophic
  forgetting (overall down, Color down) on <5k samples.

## 3. Ranked run list

GPU-time estimates: VQA-RAD train = 302 steps (~2.4 h at 29 s/it);
SLAKE train = 923 steps (s/it unmeasured; SLAKE images are
smaller on average — gate: measure first 20 steps, re-plan if
>20 s/it, i.e. >5.1 h/run). Evals: SLAKE plain ~0.26 h,
VQA-RAD plain ~0.7 h (archived wall times; 589824-pinned eval
may differ). Setup/rebuild per session ~0.5 h. Quota ~20 h.

| # | Run | Config diff vs main | Train | Est. GPU h | Primary / watchpoint |
|---|---|---|---|---|---|
| B0 | Eval-only resolution probe, zero-shot plain, SLAKE at 262144/589824/1048576 + VQA-RAD at 589824 (new anchor) | eval flag only | none | ~1.5 | Does resolution move zero-shot open recall / Color at all? |
| B1 | SLAKE main LoRA, frozen, 589824 (the missing control) | none | SLAKE | ~4-5 + evals 1 | Overall vs 0.585 zero-shot; Yes-gap; Color |
| B2 | SLAKE projector unfrozen | merger target | SLAKE | ~4-5 + evals 1 | Finding-prior analogue + Yes-gap vs B1 |
| B3 | Resolution train tier, direction set by B0: SLAKE res1048576 if probe gains, else res262144 (cost-saving claim) | image_max_pixels (+cutoff 1536 if high) | SLAKE | ~6-8 high / ~3 low + evals | Open recall + small-detail categories vs B1; cost per point |
| B4 | VQA-RAD projector unfrozen (bad-case slice recount) | merger target | VQA-RAD | ~2.4 + evals 1 | Finding prior 49 -> ? on locked 144 |
| B5 | Vision unfrozen lr5e5 (only if B2/B4 signal) | freeze_vision_tower false, lr 5e-5 | SLAKE | ~4-5 + evals | Overall + Color vs B1 and frozen lr5e5 |

Ordering rationale: B0 is eval-only and can kill the expensive
high-resolution training run before it starts. B1 is not optional
— without a frozen SLAKE control, B2/B3 have nothing to contrast
against. B2 before B3 because the finding-prior class is the
largest unmoved error population (49) while small-lesion is 31
and resolution is, per REPORT.md Section 4.7, a minority lever. B4
reuses the locked bad-case slice for the cleanest class-level
before/after. B5 is explicitly conditional.

Budget: B0+B1+B2 ≈ 11-13 h including evals and one rebuild —
fits the ~20 h quota with margin. B3-high pushes to ~19-21 h
(tight; drop VQA-RAD cross-eval for B3 if needed, keep SLAKE
eval). B4/B5 likely spill to next week's quota unless SLAKE
s/it comes in low. Do not start a training run that cannot
finish + archive inside the session.

## 4. Decision rules (pre-registered)

- A contrast **wins** if overall plain improves >= 2 pts on SLAKE
  (n=1061) or >= 3 pts on VQA-RAD (n=451) over its control, with
  a paired bootstrap CI on the difference excluding 0, **and**
  its watchpoint moves the right way (Yes-gap shrinks for B2/B4;
  open recall / detail categories up for B3) without Color
  collapsing below 0.20 on SLAKE.
- Inside-CI differences are reported as no difference. A
  watchpoint-only move (e.g. Yes-gap halves, overall flat) is a
  mechanistic finding, reported as such, not rounded up to a win.
- If B0 shows no zero-shot resolution effect (all tiers inside
  CI), B3 becomes the low tier: the claim flips to "262144 loses
  nothing and trains ~40% faster", which is also a result.
- If B2 and B4 both fail to move finding priors, stop visual-side
  unfreezing (skip B5): the prior is then a data/objective
  problem, and the next lever is data scale or class balancing,
  not more unfrozen parameters.
- Every run reports cost per point: GPU-hours and peak memory
  from cost_ledger.json next to the metric delta.

## 5. Configs

Existing (geometry corrected to 1x16 + eval batch 1 + save every
50 in this revision; previously 4x4, which OOMs):
`configs/train_{vqa_rad,slake}.yaml` and
`configs/` projector/vision/rank/lr variants.

New in this revision:
- `train_{vqa_rad,slake}_res262144.yaml`,
  `train_{vqa_rad,slake}_res1048576.yaml` (cutoff_len 1536)
- `train_{vqa_rad,slake}_vision_unfrozen_lr5e5.yaml`

Eval command pattern (resolution must match the adapter):
`python eval_zeroshot.py --test data/slake_test.jsonl --mode plain
--dtype fp16 --image-max-pixels <tier> [--adapter <dir>] --tag <run>`

## 6. Outcomes and gating decisions (2026-12-28)

- **B0 done.** SLAKE overall 0.568 / 0.577 / 0.581 across
  262144 / 589824 / 1048576, CIs overlapping; Color peaks at
  589824 (0.588); Position flat ~0.52. Resolution is not the
  bottleneck; 589824 locked; B3 high tier not justified (low tier
  remains a cost-saving option). VQA-RAD 589824 anchor overall
  0.555, Yes-gap +0.052 vs SLAKE ~0.
- **B1 done.** SLAKE frozen LoRA overall 0.834 (closed 0.858,
  open recall 0.819), +25.7 pts vs the locked-resolution zero-shot
  aggregate 0.577 (aggregate difference; no paired CI retained);
  Color 0.912, Position 0.713, Yes-gap -0.002;
  eval_loss 0.176 / 0.138 / 0.145. Cross-eval on VQA-RAD 0.519
  (-3.6 vs the locked-resolution anchor 0.555).
- **B4 done, failed** (ran before B2 on remaining quota,
  2026-12-27 night). VQA-RAD projector unfrozen, single variable,
  303 steps single leg: overall 0.613 CI [0.571, 0.657], below
  archived frozen 0.634 (processor-default resolution; note the
  resolution difference) and below the >= 0.664 win bar. Yes-gap
  +0.087, wider than the B0 anchor's +0.052. Val eval_loss
  0.815 -> 0.892 -> 1.031, monotonic rise = overfitting at
  1,608 QA with 36.7M unfrozen merger parameters. Locked-144
  recount pending (B0 predictions not restorable; no paired CI).
- **B5 cut / suspended (2026-12-28).** If 36.7M projector
  parameters overfit at 1,608 QA, unfreezing the vision tower at
  that scale overfits harder. Not run absent a contrary B2 signal.
- **B2 retained, expectations lowered.** One run after the
  2027-01-02 reset as the data-scale control: SLAKE 4,918 QA
  (~3x VQA-RAD) tests whether the failure was parameter count or
  data size. Prior is neutral-to-negative after B4.
- **B2 stop rule:** if B2 val eval_loss rises epoch over epoch as
  in B4, visual-side unfreezing stops. Main line pivots to frozen
  LoRA + data scale / class balancing + normalized/judge
  dual-track completion on regenerated predictions.
