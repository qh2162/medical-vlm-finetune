"""Pinned upstream model code/weights (prospective pins, 2026-12-31).

torch.hub downloads and executes upstream repository code, so the
repository is pinned to a reviewed commit instead of tracking the
default branch. ``trust_repo=True`` at the call sites is explicit
acknowledgement of that code execution, scoped to this revision.

Reviewed 2026-12-31: hubconf.py and dinov2/hub/backbones.py at this
revision load dinov2_vits14 weights from
https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
via a weights_only=True state-dict load. The weights file observed
that day (88,283,115 bytes) had the sha256 below; torch.hub does not
verify it (check_hash defaults off), so verify manually after first
download if the cache is not trusted.

This pin is prospective: which upstream revision produced the
committed embeddings was not recorded, so it does not retroactively
prove historical weights.
"""

DINOV2_REPO = (
    "facebookresearch/dinov2:"
    "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
)
DINOV2_VITS14_WEIGHTS_SHA256 = (
    "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
)
