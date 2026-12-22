"""Medical VLM adaptation on a CPU budget.

Calibration layers on zero-shot VLM outputs, regression heads and an
attention adapter on a frozen DINOv2 encoder, deterministic contour
geometry, and partial fine-tuning of the encoder's last block,
evaluated out-of-fold on NSCLC-Radiomics.

Submodules are imported explicitly (``finetune.train_heads``,
``finetune.calibrate_vlm``, ``finetune.render``,
``finetune.extract_embeddings``, ``finetune.figures``) so that the
core metrics and calibration logic stay usable without PyTorch or
DICOM tooling installed.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
