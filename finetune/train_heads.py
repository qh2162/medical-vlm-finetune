"""Train regression heads on frozen DINOv2 embeddings + partial fine-tuning.

Protocol (prespecified):
- Patient-level 5-fold CV, stratified by tumor-volume quintile, seed 42.
  Every reported number is out-of-fold (OOF); no patient is in train and
  test of the same fold.
- Targets: log10 tumor volume (primary), Cox clinical+imaging risk
  percentile (secondary). Survival C-index of the OOF risk predictions
  is reported as a downstream check.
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

SEED = 42


def volume_metrics(y_true_cm3: np.ndarray, pred_cm3: np.ndarray) -> dict:
    lt, lp = np.log10(y_true_cm3), np.log10(np.maximum(pred_cm3, 1e-6))
    return {
        "spearman_rho": float(stats.spearmanr(lt, lp).statistic),
        "mae_log10": float(np.mean(np.abs(lp - lt))),
        "median_ratio_pred_over_gt": float(np.median(pred_cm3 / y_true_cm3)),
        "frac_within_2x": float(np.mean(np.abs(lp - lt) <= np.log10(2))),
        "bias_log10": float(np.mean(lp - lt)),
    }


def c_index(times, events, risk) -> float:
    """Harrell's C: higher risk should mean shorter survival."""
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



def contour_geometry(tensors) -> np.ndarray:
    """Deterministic measurements from the rendered contour itself.

    The red contour is in the input image the VLM saw; counting its
    pixels (perimeter proxy) and bounding box is measurement, not
    learning. Included as a baseline and as extra features.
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

def make_head(name: str):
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


def oof_predict(X, y, folds, head_name):
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        head = make_head(head_name)
        head.fit(X[tr], y[tr])
        pred[te] = head.predict(X[te])
    return pred


def finetune_last_block(tensors, y, folds, epochs=5, lr=1e-4, bs=32):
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
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                              trust_repo=True)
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
    y_mean, y_std = float(y.mean()), float(y.std())
    for fold_i, (tr, te) in enumerate(folds):
        torch.manual_seed(SEED + fold_i)
        block = copy.deepcopy(backbone.blocks[-1])
        norm = copy.deepcopy(backbone.norm)
        head = nn.Linear(384, 1)
        params = list(block.parameters()) + list(norm.parameters()) \
            + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        y_tr = torch.tensor((y[tr] - y_mean) / y_std, dtype=torch.float32)
        rng = np.random.default_rng(SEED + fold_i)

        def forward(tok):
            return head(norm(block(tok))[:, 0]).squeeze(1)

        for epoch in range(epochs):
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



def attention_pool_adapter(tensors, y, folds, epochs=60, lr=1e-3, bs=32):
    """Train an attention-pooling adapter over frozen DINOv2 patch tokens.

    A learned query attends over the 256 patch tokens; pooled features
    feed a small MLP head. Only the adapter (~50k params) trains, so a
    full 5-fold run takes minutes on CPU. This is the parameter-
    efficient adaptation that fits the hardware budget.
    """
    import torch
    from torch import nn

    torch.set_num_threads(4)
    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                              trust_repo=True)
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
    y_mean, y_std = float(y.mean()), float(y.std())
    for fold_i, (tr, te) in enumerate(folds):
        torch.manual_seed(SEED + fold_i)
        model = Adapter()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        y_tr = torch.tensor((y[tr] - y_mean) / y_std, dtype=torch.float32)
        rng = np.random.default_rng(SEED + fold_i)
        for epoch in range(epochs):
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
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            outs = [model(tokens[te[j:j + bs]]).numpy()
                    for j in range(0, len(te), bs)]
        pred[te] = np.concatenate(outs) * y_std + y_mean
        print(f"  adapter fold {fold_i + 1}/5 done", flush=True)
    return pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--embeddings", default="results/embeddings.npz")
    ap.add_argument("--skip-finetune", action="store_true")
    args = ap.parse_args()
    root = Path(args.data_root)
    z = np.load(args.embeddings)
    ids = [str(x) for x in z["patient_id"]]
    feats = pd.read_csv(root / "output" / "features_merged_clinical.csv") \
        .set_index("PatientID").loc[ids]
    risk = pd.read_csv(root.parent / "medrax-gemini" / "cohort_risk_scores.csv") \
        .set_index("PatientID").loc[ids]
    volume = feats["shape_volume_cm3"].to_numpy(float)
    log_vol = np.log10(volume)
    cox_pct = stats.rankdata(risk["risk_clinical_plus_imaging"]) / len(ids) * 100
    times = feats["Survival.time"].to_numpy(float)
    events = feats["deadstatus.event"].to_numpy(float)
    quintile = pd.qcut(volume, 5, labels=False)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED)
                 .split(np.zeros(len(ids)), quintile))

    results: dict = {"n": len(ids), "seed": SEED, "volume": {}, "risk": {}}
    preds = pd.DataFrame({"PatientID": ids, "gt_volume_cm3": volume,
                          "cox_percentile": cox_pct,
                          "survival_days": times, "event": events})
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
        p_risk = oof_predict(X, cox_pct, folds, "ridge")
        results["risk"][f"{cond}_ridge"] = {
            "spearman_vs_cox_percentile":
                float(stats.spearmanr(cox_pct, p_risk).statistic),
            "mae_percentile_points": float(np.mean(np.abs(p_risk - cox_pct))),
            "survival_c_index": c_index(times, events, p_risk),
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

    Path("results").mkdir(exist_ok=True)
    preds.to_csv("results/oof_predictions.csv", index=False)
    with open("results/summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("wrote results/oof_predictions.csv, results/summary.json")


if __name__ == "__main__":
    main()
