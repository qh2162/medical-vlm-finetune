# Contributing

Thanks for your interest in this project. It is a small research
codebase; contributions that improve correctness, reproducibility, or
clarity are welcome.

## Development setup

```bash
git clone https://github.com/qh2162/medical-vlm-finetune.git
cd medical-vlm-finetune
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

The core install (no PyTorch, no DICOM data) is enough for the tests,
the calibration code, and the smoke reproduction. Install
`requirements-full.txt` only if you need DICOM rendering or DINOv2
embedding extraction / partial fine-tuning.

## Checks before opening a pull request

```bash
ruff check .
pytest -q
python tests/test_smoke.py
python scripts/reproduce.py
```

All four must pass; CI runs the same commands on Python 3.10 and 3.12.

## Guidelines

- **Keep the protocol honest.** Study A volume numbers are
  out-of-fold with patient-level splits (seed 42); historical
  risk-head numbers are methodologically compromised by
  teacher-target leakage (see README correction) and must not be
  presented as clean out-of-fold estimates. Do not tune on test
  folds, and state the seed and split for any new result. CI covers
  core tests and the smoke reproduction only — not PyTorch/DICOM
  pipelines or the `medical_vqa/` GPU study.
- **Update results and README together.** If a change alters a number,
  regenerate the relevant file under `results/` and update the README
  table in the same pull request. `tests/test_results.py` checks the
  committed summaries against the per-patient predictions.
- **No patient data in the repository.** NSCLC-Radiomics is public and
  de-identified, but DICOM files, embeddings (`results/embeddings.npz`),
  and any derived per-patient data beyond the committed
  `results/oof_predictions.csv` must not be committed.
- **Style.** Ruff configuration lives in `pyproject.toml`; new public
  functions need a docstring and type hints.
- **Scope.** This is a research evaluation, not a clinical tool.
  Changes that imply clinical readiness will not be merged.

## Reporting issues

Please include the command you ran, the full error output, your Python
version, and whether you installed the core or full requirements.
