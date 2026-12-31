"""Extract frozen DINOv2-S embeddings for every patient, both conditions.

Also caches the 224x224 input tensors so the partial fine-tuning run
(last transformer block) does not need to re-read DICOM.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .render import largest_slice_rgb, load_volume_and_mask
from .upstream import DINOV2_REPO

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(rgb512: np.ndarray) -> np.ndarray:
    """Convert a rendered slice to a DINOv2 input tensor.

    Args:
        rgb512: uint8 RGB image ``[512, 512, 3]`` from
            ``finetune.render.largest_slice_rgb``.

    Returns:
        float32 array ``[3, 224, 224]``, resized bilinearly and
        normalized with ImageNet mean/std.
    """
    from PIL import Image
    img = Image.fromarray(rgb512).resize((224, 224), Image.BILINEAR)
    x = np.asarray(img, np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True,
                    help="nsclc-radiomics dir with data/dicom and output/")
    ap.add_argument("--out", default="results/embeddings.npz",
                    help="output .npz path (default: %(default)s); "
                         "gitignored, ~44 MB for 422 patients")
    ap.add_argument("--limit", type=int, default=0,
                    help="only process the first N patients (0 = all)")
    args = ap.parse_args()
    root = Path(args.data_root)
    feats = pd.read_csv(root / "output" / "features_merged_clinical.csv")
    ids = feats["PatientID"].tolist()
    if args.limit:
        ids = ids[: args.limit]

    import torch
    torch.set_num_threads(4)
    # Pinned reviewed revision; trust_repo=True acknowledges
    # execution of upstream code at that revision (see upstream.py).
    model = torch.hub.load(DINOV2_REPO, "dinov2_vits14",
                           trust_repo=True)
    model.eval()

    tensors = {"contour": [], "raw": []}
    done, failed = [], []
    t0 = time.time()
    for i, pid in enumerate(ids):
        try:
            vol, mask, ps, _dz = load_volume_and_mask(
                root / "data" / "dicom", root / "output" / "series_list.csv", pid)
            for cond in tensors:
                tensors[cond].append(
                    to_tensor(largest_slice_rgb(vol, mask, ps, cond)))
            done.append(pid)
        except Exception as e:  # keep going; report at the end
            failed.append((pid, str(e)[:120]))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(ids)} rendered, {time.time() - t0:.0f}s",
                  flush=True)

    out = {"patient_id": np.array(done)}
    for cond, arr in tensors.items():
        x = np.stack(arr)
        out[f"tensor_{cond}"] = x.astype(np.float16)
        embs = []
        with torch.no_grad():
            for j in range(0, len(x), 16):
                embs.append(model(torch.from_numpy(x[j:j + 16])).numpy())
        out[f"emb_{cond}"] = np.concatenate(embs).astype(np.float32)
        print(cond, out[f"emb_{cond}"].shape)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"saved {args.out}: {len(done)} patients, failed={failed}, "
          f"{time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
