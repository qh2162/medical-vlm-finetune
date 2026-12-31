# Feasibility: what "fine-tune the VLM" can mean on CPU-only hardware

Hardware budget for this project: 4 CPU cores (throttled), ~8 GB RAM,
no GPU. Four adaptation routes were assessed before choosing the design.


**Update (2026-12-31):** this document records the original
CPU-only assessment for the NSCLC study and is kept for provenance.
A GPU LoRA study was subsequently run (`medical_vqa/`, Qwen2.5-VL-3B
on SLAKE/VQA-RAD); statements below about GPU routes are historical
estimates, not current constraints.
## A. LoRA fine-tune a small open VLM (Qwen2-VL-2B / SmolVLM) — rejected

A 2B-parameter VLM in bf16 needs ~4 GB for weights alone; LoRA training
adds gradients, optimizer states for the adapters, activations for image
+ text tokens, and the frozen-base forward/backward pass. On this
machine that exceeds RAM before throughput is even considered, and CPU
throughput for a 2B transformer is orders of magnitude below what even
a few hundred training steps need. Measured reference point on this
machine: one training step (batch 32) through a single DINOv2-S
transformer block (22M-parameter model) takes 2.7 s. A 2B VLM has
~100x the parameters and far longer sequences; a meaningful LoRA run
is not feasible here. It becomes feasible with one consumer GPU
(>=16 GB) — the training data pipeline in this repo (rendered slices +
structured targets) is exactly what such a run would consume.

## B. Fine-tune via the Gemini API — not available

The Gemini API / AI Studio no longer offers a tunable model (the last
one, Gemini 1.5 Flash-001, was deprecated in May 2025). Gemini tuning
exists only through Google Cloud's enterprise platform, which requires
a billing-enabled Cloud project; there is no free tier for tuning.
The free-tier API key used for the companion evaluation therefore
cannot be used to fine-tune.

## C. Calibration layer on VLM outputs — done

Learn a correction on part of the patients, test held-out. No weight
access needed. Results in `results/calibration.json`: a one-parameter
multiplicative correction removes most of the volume bias
(median ratio 0.54 -> 1.00, MAE log10 0.32 -> 0.22, leave-one-out).

## D. Train on a frozen vision encoder — done (core of this repo)

DINOv2-S (22M params) runs on CPU: embedding extraction for 422
patients x 2 input conditions took ~20 min, mostly DICOM rendering.
Heads (ridge / random forest / MLP), an attention-pooling adapter over
patch tokens, and partial fine-tuning of the last transformer block
(with the frozen trunk's tokens cached, 5 epochs) all train on CPU.
Full last-block training at 30 epochs would take ~74 min at the
measured 2.7 s/step; 5 epochs is the budget used here.
