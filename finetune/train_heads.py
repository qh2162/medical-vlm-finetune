"""Train regression heads on frozen DINOv2 embeddings + partial fine-tuning.

Protocol (prespecified):
- Patient-level 5-fold CV, stratified by tumor-volume quintile, seed 42.
  Every reported number is out-of-fold (OOF); no patient is in train and
  test of the same fold.
- Targets: log10 tumor volume (primary) and a Cox clinical+imaging
  risk percentile (secondary). The risk target is generated nested
  inside each student outer fold (``finetune.nested_teacher``):
  training targets are inner-cross-fitted within the outer-training
  partition and the held-out reference comes from a teacher fit on
  that partition only, so no held-out outcome, feature, or rank
  enters any training label. The historical flat target (percentile
  of the procova-simulation cross-fitted ``score_combined`` under
  mismatched teacher folds) leaked held-out outcomes through the
  teacher and is retained only behind ``--risk-mode legacy-oof``
  for provenance; its numbers are methodologically compromised.
  Survival C-index of the OOF risk predictions is reported as a
  downstream check.
- Heads on frozen embeddings: ridge (alpha by inner CV), random forest,
  MLP. Conditions: contour input (same image the zero-shot VLM saw) and
  raw input (no contour/scale bar).
- Partial fine-tuning: unfreeze the last DINOv2 transformer block + a
  linear head, train on the contour tensors with flip augmentation,
  same folds. This is the CPU-feasible slice of "fine-tune the vision
  model"; full VLM LoRA is documented as infeasible in the README.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .nested_teacher import (
    NestedTeacherResult,
    generate_nested_teacher_targets,
)
from .upstream import DINOV2_REPO

SEED = 42

# Teacher covariates: the historical clinical+imaging Cox design
# (5 clinical + 46 shape_/fo_/glcm_ imaging features = 51).
TEACHER_CLINICAL_COLS = ["age", "clinical.T.Stage", "Clinical.N.Stage",
                         "Clinical.M.Stage", "gender"]
TEACHER_IMAGE_PREFIXES = ("shape_", "fo_", "glcm_")


def volume_metrics(
    y_true_cm3: np.ndarray, pred_cm3: np.ndarray
) -> dict[str, float]:
    """Volume-prediction metrics in log10 space.

    Args:
        y_true_cm3: Measured tumor volumes (cm3), strictly positive.
        pred_cm3: Predicted volumes (cm3); values below 1e-6 are
            clipped before taking log10.

    Returns:
        Dict with ``spearman_rho``, ``mae_log10``,
        ``median_ratio_pred_over_gt``, ``frac_within_2x`` (fraction of
        predictions within a factor of two of measured), and
        ``bias_log10`` (mean signed log10 error).
    """
    lt, lp = np.log10(y_true_cm3), np.log10(np.maximum(pred_cm3, 1e-6))
    return {
        "spearman_rho": float(stats.spearmanr(lt, lp).statistic),
        "mae_log10": float(np.mean(np.abs(lp - lt))),
        "median_ratio_pred_over_gt": float(np.median(pred_cm3 / y_true_cm3)),
        "frac_within_2x": float(np.mean(np.abs(lp - lt) <= np.log10(2))),
        "bias_log10": float(np.mean(lp - lt)),
    }


def c_index(
    times: np.ndarray, events: np.ndarray, risk: np.ndarray
) -> float:
    """Harrell's concordance index (higher risk = shorter survival).

    Args:
        times: Observed survival / censoring times.
        events: 1 if the event was observed, 0 if censored.
        risk: Predicted risk score; larger means higher risk.

    Returns:
        Fraction of comparable pairs ordered correctly (ties count
        one half), or NaN if there are no comparable pairs.
    """
    num = den = 0.0
    order = np.argsort(times)
    t, e, r = times[order], events[order], risk[order]
    for i in range(len(t)):
        if e[i] != 1:
            continue
        later = t > t[i]
        den += later.sum()
        num += (r[later] < r[i]).sum() + 0.5 * (r[later] == r[i]).sum()
    return float(num / den) if den else float("nan")


def contour_geometry(tensors: np.ndarray) -> np.ndarray:
    """Deterministic measurements from the rendered contour itself.

    The red contour is in the input image the VLM saw; counting its
    pixels (perimeter proxy) and bounding box is measurement, not
    learning. Included as a baseline and as extra features.

    Args:
        tensors: Normalized contour-condition inputs, float array
            ``[n, 3, 224, 224]`` (ImageNet mean/std, as produced by
            ``finetune.extract_embeddings.to_tensor``).

    Returns:
        Float feature matrix ``[n, 12]``: for each of four redness
        thresholds, ``log1p(pixel count)`` and the contour bounding-box
        height/width as fractions of the image size. Patients with no
        contour pixels above a threshold get zeros for that block.
    """
    x = tensors.astype(np.float32)
    diff = x[:, 0] - x[:, 1]  # red contour: R >> G after normalization
    feats = []
    for th in (0.3, 0.5, 0.8, 1.0):
        m = diff > th
        cnt = m.sum(axis=(1, 2)).astype(float)
        rows = np.where(m.any(axis=2), np.arange(224)[None, :], -1)
        cols = np.where(m.any(axis=1), np.arange(224)[None, :], -1)
        h = np.where(cnt > 0, rows.max(1) - np.where(rows >= 0, rows, 999).min(1), 0)
        w = np.where(cnt > 0, cols.max(1) - np.where(cols >= 0, cols, 999).min(1), 0)
        feats += [np.log1p(cnt), h / 224.0, w / 224.0]
    return np.stack(feats, axis=1)

def make_head(name: str) -> object:
    """Create a fresh regression head (unfitted sklearn estimator).

    Args:
        name: ``"ridge"`` (standardized RidgeCV, alpha by inner CV),
            ``"random_forest"`` (500 trees), or ``"mlp"`` (one hidden
            layer of 128 units). Stochastic heads use ``SEED``.

    Raises:
        ValueError: If ``name`` is not one of the three above.
    """
    if name == "ridge":
        return make_pipeline(StandardScaler(),
                             RidgeCV(alphas=np.logspace(-1, 4, 26)))
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                     n_jobs=4, random_state=SEED)
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(128,), alpha=1.0,
                         max_iter=2000, random_state=SEED))
    raise ValueError(name)


def oof_predict(
    X: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    head_name: str,
    return_alphas: bool = False,
):
    """Out-of-fold predictions: fit on train folds, predict held-out.

    Args:
        X: Feature matrix ``[n, d]``.
        y: Target vector ``[n]``.
        folds: ``(train_idx, test_idx)`` pairs covering every patient
            exactly once as a test index.
        head_name: Head to fit per fold, see :func:`make_head`.

    Returns:
        Prediction vector ``[n]``; every entry comes from a model that
        never saw that patient in training. With ``return_alphas``,
        also returns the per-fold ridge alpha chosen by generalized
        cross-validation (``None`` entries for non-ridge heads).
    """
    pred = np.full(len(y), np.nan)
    alphas: list[float | None] = []
    for tr, te in folds:
        head = make_head(head_name)
        head.fit(X[tr], y[tr])
        pred[te] = head.predict(X[te])
        alphas.append(float(head[-1].alpha_) if head_name == "ridge"
                      else None)
    if return_alphas:
        return pred, alphas
    return pred


def fold_target_stats(
    y: np.ndarray, tr: np.ndarray
) -> tuple[float, float]:
    """Target normalization statistics from training-fold targets only.

    Held-out targets must not influence training normalization or the
    inverse transform, so mean/std are computed on ``y[tr]`` inside
    each outer fold (population std, ddof=0, as before).
    """
    return float(y[tr].mean()), float(y[tr].std())


def oof_predict_per_fold_targets(
    X: np.ndarray,
    y_by_fold: list[np.ndarray],
    folds: list[tuple[np.ndarray, np.ndarray]],
    head_name: str = "ridge",
) -> tuple[np.ndarray, list[float | None]]:
    """OOF predictions when each fold has its own training target.

    Args:
        X: Feature matrix ``[n, d]``.
        y_by_fold: One target vector per fold, aligned with that
            fold's training indices (e.g. nested teacher percentiles,
            which exist only relative to an outer-training partition).
        folds: ``(train_idx, test_idx)`` pairs.
        head_name: Head to fit per fold, see :func:`make_head`.

    Returns:
        ``(pred, alphas)``: held-out prediction vector ``[n]`` and
        per-fold ridge alphas (``None`` for non-ridge heads).
    """
    if len(y_by_fold) != len(folds):
        raise ValueError("y_by_fold must have one entry per fold")
    n = X.shape[0]
    pred = np.full(n, np.nan)
    alphas: list[float | None] = []
    for (tr, te), y_tr in zip(folds, y_by_fold, strict=True):
        if len(y_tr) != len(tr):
            raise ValueError("per-fold target length != train fold size")
        head = make_head(head_name)
        head.fit(X[tr], y_tr)
        pred[te] = head.predict(X[te])
        alphas.append(float(head[-1].alpha_) if head_name == "ridge"
                      else None)
    if np.isnan(pred).any():
        raise ValueError("folds do not cover every patient exactly once")
    return pred, alphas


def teacher_design(feats: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Historical 51-covariate Cox teacher design matrix.

    Args:
        feats: Features/clinical table indexed by patient, with the
            clinical columns and ``shape_``/``fo_``/``glcm_`` imaging
            columns. M stage and sex are binarized exactly as in the
            historical teacher (M > 0; gender == "male").

    Returns:
        ``(X, names)``: float design matrix ``[n, 51]`` and the
        ordered covariate names.
    """
    img_cols = [c for c in feats.columns
                if c.startswith(TEACHER_IMAGE_PREFIXES)]
    cols = TEACHER_CLINICAL_COLS + img_cols
    X = feats[cols].copy()
    X["Clinical.M.Stage"] = (X["Clinical.M.Stage"] > 0).astype(float)
    X["gender"] = (X["gender"] == "male").astype(float)
    return X.to_numpy(dtype=float), cols


def nested_risk_targets(
    ids: list[str],
    feats: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> NestedTeacherResult:
    """Nested teacher targets/reference for the student outer folds.

    ``feats`` must be row-aligned with ``ids`` and carry
    ``Survival.time`` / ``deadstatus.event``. See
    :mod:`finetune.nested_teacher` for the contract and provenance.
    """
    X_teacher, names = teacher_design(feats)
    return generate_nested_teacher_targets(
        ids, X_teacher,
        feats["Survival.time"].to_numpy(float),
        feats["deadstatus.event"].to_numpy(int),
        [(list(tr), list(te)) for tr, te in folds],
        feature_names=names)


def nested_target_vectors(
    result: NestedTeacherResult,
    ids: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Align a nested result to fold order.

    Returns:
        ``(y_by_fold, reference_eta, reference_percentile)`` where
        ``y_by_fold[k]`` is the training-target percentile aligned
        with ``folds[k]`` training indices, and the reference vectors
        are aligned with ``ids`` (each patient appears exactly once
        as held out).
    """
    pos = {pid: i for i, pid in enumerate(ids)}
    y_by_fold: list[np.ndarray] = []
    for k, (tr, _te) in enumerate(folds):
        rows = {r["patient_id"]: r["teacher_target_percentile"]
                for r in result.training_targets
                if r["student_outer_fold"] == k}
        y_by_fold.append(np.array([rows[ids[i]] for i in tr], dtype=float))
    ref_eta = np.full(len(ids), np.nan)
    ref_pct = np.full(len(ids), np.nan)
    for r in result.held_out_reference:
        ref_eta[pos[r["patient_id"]]] = r["reference_score_eta"]
        ref_pct[pos[r["patient_id"]]] = \
            r["reference_percentile_train_referenced"]
    if np.isnan(ref_eta).any() or np.isnan(ref_pct).any():
        raise ValueError("held-out reference does not cover every patient")
    return y_by_fold, ref_eta, ref_pct


def risk_metrics(
    pred: np.ndarray,
    reference_eta: np.ndarray,
    reference_percentile: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> dict[str, float]:
    """Nested risk-head metrics against the held-out reference.

    Primary: Spearman vs reference eta and survival C-index.
    Secondary: Spearman/MAE vs the train-referenced percentile
    (percentile MAE mixes a small teacher-strength difference; see
    ``finetune.nested_teacher``).
    """
    return {
        "spearman_vs_reference_eta":
            float(stats.spearmanr(reference_eta, pred).statistic),
        "spearman_vs_reference_percentile":
            float(stats.spearmanr(reference_percentile, pred).statistic),
        "mae_percentile_points":
            float(np.mean(np.abs(pred - reference_percentile))),
        "survival_c_index": c_index(times, events, pred),
    }


def finetune_last_block(
    tensors: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    epochs: int = 5,
    lr: float = 1e-4,
    bs: int = 32,
) -> np.ndarray:
    """Fine-tune the last DINOv2 block + linear head; OOF predictions.

    The frozen trunk (patch embed + blocks 0-10) is run once and its
    token output cached; training then backpropagates only through
    block 11, the final norm, and the head. Mathematically identical
    to end-to-end partial fine-tuning with a frozen trunk, but each
    epoch is seconds on CPU instead of minutes. Horizontal-flip
    augmentation is applied at token level (flip the 16x16 patch grid),
    which is exact for this architecture apart from positional
    embeddings already added by the frozen trunk.
    """
    import copy

    import torch
    from torch import nn

    torch.set_num_threads(4)
    backbone = torch.hub.load(DINOV2_REPO, "dinov2_vits14",
                              trust_repo=True)  # pinned; see upstream.py
    backbone.eval()
    captured = {}
    hook = backbone.blocks[-2].register_forward_hook(
        lambda _m, _i, out: captured.__setitem__("tokens", out.detach()))
    tokens = []
    with torch.no_grad():
        for j in range(0, len(tensors), 16):
            backbone(torch.from_numpy(tensors[j:j + 16].astype(np.float32)))
            tokens.append(captured["tokens"])
    hook.remove()
    tokens = torch.cat(tokens)  # [N, 257, 384]
    print(f"  cached trunk tokens {tuple(tokens.shape)}", flush=True)

    pred = np.full(len(y), np.nan)
    for fold_i, (tr, te) in enumerate(folds):
        y_mean, y_std = fold_target_stats(y, tr)
        torch.manual_seed(SEED + fold_i)
        block = copy.deepcopy(backbone.blocks[-1])
        norm = copy.deepcopy(backbone.norm)
        head = nn.Linear(384, 1)
        params = list(block.parameters()) + list(norm.parameters()) \
            + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        y_tr = torch.tensor((y[tr] - y_mean) / y_std, dtype=torch.float32)
        rng = np.random.default_rng(SEED + fold_i)

        def forward(tok, block=block, norm=norm, head=head):
            return head(norm(block(tok))[:, 0]).squeeze(1)

        for _epoch in range(epochs):
            block.train()
            perm = rng.permutation(len(tr))
            for j in range(0, len(tr), bs):
                idx = perm[j:j + bs]
                tok = tokens[tr[idx]].clone()
                flip = torch.rand(len(idx)) < 0.5
                if flip.any():  # flip 16x16 patch grid horizontally
                    patches = tok[flip, 1:].reshape(-1, 16, 16, 384)
                    tok[flip, 1:] = torch.flip(patches, dims=[2]) \
                        .reshape(-1, 256, 384)
                loss = nn.functional.mse_loss(forward(tok), y_tr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        block.eval()
        with torch.no_grad():
            outs = [forward(tokens[te[j:j + bs]]).numpy()
                    for j in range(0, len(te), bs)]
        pred[te] = np.concatenate(outs) * y_std + y_mean
        print(f"  fold {fold_i + 1}/5 done", flush=True)
    return pred


def attention_pool_adapter(
    tensors: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    epochs: int = 60,
    lr: float = 1e-3,
    bs: int = 32,
) -> np.ndarray:
    """Train an attention-pooling adapter over frozen DINOv2 patch tokens.

    A learned query attends over the 256 patch tokens; pooled features
    feed a small MLP head. Only the adapter (~50k params) trains, so a
    full 5-fold run takes minutes on CPU. This is the parameter-
    efficient adaptation that fits the hardware budget.
    """
    import torch
    from torch import nn

    torch.set_num_threads(4)
    backbone = torch.hub.load(DINOV2_REPO, "dinov2_vits14",
                              trust_repo=True)  # pinned; see upstream.py
    backbone.eval()
    captured = {}
    hook = backbone.blocks[-1].register_forward_hook(
        lambda _m, _i, out: captured.__setitem__("tokens", out.detach()))
    tokens = []
    with torch.no_grad():
        for j in range(0, len(tensors), 16):
            backbone(torch.from_numpy(tensors[j:j + 16].astype(np.float32)))
            tokens.append(backbone.norm(captured["tokens"]))
    hook.remove()
    tokens = torch.cat(tokens)  # [N, 257, 384]
    print(f"  cached patch tokens {tuple(tokens.shape)}", flush=True)

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.query = nn.Parameter(torch.randn(384) * 0.02)
            self.key = nn.Linear(384, 384)
            self.mlp = nn.Sequential(nn.Linear(768, 128), nn.GELU(),
                                     nn.Dropout(0.1), nn.Linear(128, 1))

        def forward(self, tok):
            attn = torch.softmax(
                self.key(tok[:, 1:]) @ self.query / 384 ** 0.5, dim=1)
            pooled = (attn.unsqueeze(-1) * tok[:, 1:]).sum(1)
            return self.mlp(torch.cat([tok[:, 0], pooled], dim=1)).squeeze(1)

    pred = np.full(len(y), np.nan)
    for fold_i, (tr, te) in enumerate(folds):
        y_mean, y_std = fold_target_stats(y, tr)
        torch.manual_seed(SEED + fold_i)
        model = Adapter()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        y_tr = torch.tensor((y[tr] - y_mean) / y_std, dtype=torch.float32)
        rng = np.random.default_rng(SEED + fold_i)
        for _epoch in range(epochs):
            model.train()
            perm = rng.permutation(len(tr))
            for j in range(0, len(tr), bs):
                idx = perm[j:j + bs]
                tok = tokens[tr[idx]].clone()
                flip = torch.rand(len(idx)) < 0.5
                if flip.any():
                    patches = tok[flip, 1:].reshape(-1, 16, 16, 384)
                    tok[flip, 1:] = torch.flip(patches, dims=[2]) \
                        .reshape(-1, 256, 384)
                loss = nn.functional.mse_loss(model(tok), y_tr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            outs = [model(tokens[te[j:j + bs]]).numpy()
                    for j in range(0, len(te), bs)]
        pred[te] = np.concatenate(outs) * y_std + y_mean
        print(f"  adapter fold {fold_i + 1}/5 done", flush=True)
    return pred


def load_oof_risk_percentile(path: Path, ids: list[str]) -> np.ndarray:
    """Load cross-fitted Cox scores and return cohort percentiles.

    Legacy path: the percentile ranks over the full file cohort and
    the scores were cross-fitted under the teacher's own folds, so
    consuming them under different student folds leaks held-out
    outcomes through the teacher. Kept for historical provenance
    and the calibration reference; the risk head defaults to nested
    targets (:func:`nested_risk_targets`).

    Args:
        path: CSV with ``PatientID`` and ``score_combined`` columns
            (procova-simulation ``results/oof_scores.csv``).
        ids: Patient IDs in the order percentiles are needed.

    Returns:
        Percentile (rank within the full file cohort, 0-100) per id.

    Raises:
        ValueError: If ``score_combined`` is absent (e.g. a legacy
            full-cohort apparent-score file) or an id is missing.
    """
    risk = pd.read_csv(path)
    if "score_combined" not in risk.columns:
        raise ValueError(
            f"{path} has no score_combined column; pass the cross-fitted "
            "oof_scores.csv from procova-simulation, not full-cohort "
            "apparent Cox scores")
    risk = risk.set_index("PatientID")
    missing = [i for i in ids if i not in risk.index]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} patient IDs")
    pct = stats.rankdata(risk["score_combined"]) / len(risk) * 100
    by_id = dict(zip(risk.index.astype(str), pct, strict=True))
    return np.array([by_id[i] for i in ids], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True,
                    help="nsclc-radiomics dir with output/ feature tables")
    ap.add_argument("--embeddings", default="results/embeddings.npz",
                    help="embeddings .npz from finetune.extract_embeddings")
    ap.add_argument("--risk-mode", choices=("nested", "legacy-oof"),
                    default="nested",
                    help="risk target generation (default: %(default)s). "
                         "'nested' refits the Cox teacher inside each "
                         "student outer fold (leakage-safe). "
                         "'legacy-oof' reproduces the historical flat "
                         "mismatched-fold target from --risk-scores; "
                         "its numbers are methodologically compromised "
                         "and kept for provenance only.")
    ap.add_argument("--risk-scores", default=None,
                    help="cross-fitted OOF scores CSV with PatientID and "
                         "score_combined (procova-simulation "
                         "results/oof_scores.csv); only used with "
                         "--risk-mode legacy-oof; defaults to "
                         "<data-root>/../procova-simulation-repo/"
                         "results/oof_scores.csv")
    ap.add_argument("--out-dir", default="results",
                    help="output directory (default: %(default)s)")
    ap.add_argument("--skip-finetune", action="store_true",
                    help="skip last-block fine-tuning and the adapter")
    args = ap.parse_args()
    root = Path(args.data_root)
    z = np.load(args.embeddings, allow_pickle=False)
    ids = [str(x) for x in z["patient_id"]]
    feats = pd.read_csv(root / "output" / "features_merged_clinical.csv") \
        .set_index("PatientID").loc[ids]
    volume = feats["shape_volume_cm3"].to_numpy(float)
    log_vol = np.log10(volume)
    times = feats["Survival.time"].to_numpy(float)
    events = feats["deadstatus.event"].to_numpy(float)
    quintile = pd.qcut(volume, 5, labels=False)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED)
                 .split(np.zeros(len(ids)), quintile))

    # Risk target. Nested (default): per-fold inner-cross-fitted
    # training percentiles + held-out reference from a teacher fit on
    # the outer-training partition only. Legacy: the historical flat
    # mismatched-fold percentile (compromised; provenance only).
    nested_result = None
    y_by_fold = ref_eta = ref_pct = cox_pct = None
    if args.risk_mode == "nested":
        nested_result = nested_risk_targets(ids, feats, folds)
        y_by_fold, ref_eta, ref_pct = nested_target_vectors(
            nested_result, ids, folds)
        risk_target = {
            "mode": "nested",
            "definition": "per-outer-fold inner-cross-fitted Cox "
                          "teacher percentile within the outer-"
                          "training partition (rank/(n_train+1)*100); "
                          "held-out reference from a teacher fit on "
                          "the outer-training partition only, "
                          "train-referenced percentile",
            "leakage_safe": True,
        }
    else:
        warnings.warn(
            "--risk-mode legacy-oof reproduces the historical flat "
            "mismatched-fold teacher target; held-out outcomes leak "
            "through the teacher and the risk numbers are NOT "
            "leakage-safe", UserWarning, stacklevel=2)
        risk_path = (Path(args.risk_scores) if args.risk_scores
                     else root.parent / "procova-simulation-repo"
                     / "results" / "oof_scores.csv")
        if not risk_path.exists():
            raise FileNotFoundError(
                f"OOF risk scores not found at {risk_path}; pass "
                "--risk-scores with procova-simulation "
                "results/oof_scores.csv")
        cox_pct = load_oof_risk_percentile(risk_path, ids)
        risk_target = {
            "mode": "legacy-oof",
            "source": "procova-simulation results/oof_scores.csv",
            "column": "score_combined",
            "definition": "percentile of cross-fitted out-of-fold "
                          "clinical+imaging Cox score within the "
                          "422-patient cohort (teacher folds differ "
                          "from student folds)",
            "leakage_safe": False,
        }

    results: dict = {"n": len(ids), "seed": SEED, "volume": {}, "risk": {},
                     "risk_target": risk_target}
    preds = pd.DataFrame({"PatientID": ids, "gt_volume_cm3": volume,
                          "survival_days": times, "event": events})
    if args.risk_mode == "nested":
        preds["cox_reference_eta"] = ref_eta
        preds["cox_reference_percentile"] = ref_pct
    else:
        preds["cox_percentile"] = cox_pct
    for cond in ("contour", "raw"):
        X = z[f"emb_{cond}"]
        for head_name in ("ridge", "random_forest", "mlp"):
            t0 = time.time()
            p = oof_predict(X, log_vol, folds, head_name)
            key = f"{cond}_{head_name}"
            results["volume"][key] = volume_metrics(volume, 10 ** p)
            results["volume"][key]["train_seconds"] = round(time.time() - t0, 1)
            preds[f"pred_log10vol_{key}"] = p
            print(key, results["volume"][key], flush=True)
        # risk head: ridge on embeddings -> Cox percentile
        if args.risk_mode == "nested":
            p_risk, alphas = oof_predict_per_fold_targets(
                X, y_by_fold, folds, "ridge")
            results["risk"][f"{cond}_ridge"] = risk_metrics(
                p_risk, ref_eta, ref_pct, times, events)
            results["risk"][f"{cond}_ridge"]["alphas_by_fold"] = alphas
        else:
            p_risk, alphas = oof_predict(
                X, cox_pct, folds, "ridge", return_alphas=True)
            results["risk"][f"{cond}_ridge"] = {
                "spearman_vs_cox_percentile":
                    float(stats.spearmanr(cox_pct, p_risk).statistic),
                "mae_percentile_points":
                    float(np.mean(np.abs(p_risk - cox_pct))),
                "survival_c_index": c_index(times, events, p_risk),
                "alphas_by_fold": alphas,
            }
        preds[f"pred_cox_pct_{cond}_ridge"] = p_risk
        print(f"risk {cond}_ridge", results["risk"][f"{cond}_ridge"], flush=True)


    geo = contour_geometry(z["tensor_contour"])
    for key, X in (("contour_geometry_ridge", geo),
                   ("contour_emb_plus_geometry_ridge",
                    np.concatenate([z["emb_contour"], geo], axis=1))):
        p = oof_predict(X, log_vol, folds, "ridge")
        results["volume"][key] = volume_metrics(volume, 10 ** p)
        preds[f"pred_log10vol_{key}"] = p
        print(key, results["volume"][key], flush=True)

    if not args.skip_finetune:
        t0 = time.time()
        p = finetune_last_block(z["tensor_contour"], log_vol, folds)
        results["volume"]["contour_last_block_finetune"] = \
            volume_metrics(volume, 10 ** p)
        results["volume"]["contour_last_block_finetune"]["train_seconds"] = \
            round(time.time() - t0, 1)
        preds["pred_log10vol_contour_last_block_finetune"] = p
        print("contour_last_block_finetune",
              results["volume"]["contour_last_block_finetune"], flush=True)


        t0 = time.time()
        p = attention_pool_adapter(z["tensor_contour"], log_vol, folds)
        results["volume"]["contour_attention_adapter"] = \
            volume_metrics(volume, 10 ** p)
        results["volume"]["contour_attention_adapter"]["train_seconds"] = \
            round(time.time() - t0, 1)
        preds["pred_log10vol_contour_attention_adapter"] = p
        print("contour_attention_adapter",
              results["volume"]["contour_attention_adapter"], flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if nested_result is not None:
        # Aggregate provenance only: full records carry training-ID-set
        # hashes (participant-level provenance) and stay private.
        with open(out_dir / "nested_teacher_provenance.json", "w",
                  encoding="utf-8") as f:
            json.dump([r.to_public_dict()
                       for r in nested_result.provenance], f, indent=2)
    preds.to_csv(out_dir / "oof_predictions.csv", index=False)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_dir / 'oof_predictions.csv'}, "
          f"{out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
