"""POCUSKit — a 117K-parameter U-Net for narrow ultrasound tasks.

The architecture is a textbook three-level U-Net (Ronneberger et al., 2015)
with two 3x3 convs + BN + ReLU per block. What is unusual is the scale: 117K
parameters (0.48 MB in fp32), which makes it usable on CPU at ~40 ms/frame for
256x256 inputs.

Checkpoints trained in the original project used three different key layouts:

    e1.0.weight / u2.weight / d2.0.weight    # flat Sequential blocks (cardiac)
    e1.f.0.weight / up3.weight / d3.f.0.weight  # module-wrapped blocks
    head.bias                                # 1x1 layer named `head`

``remap_state_dict`` normalises all of them to the naming used here.
"""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["POCUSKit", "remap_state_dict", "load_checkpoint", "num_params"]


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """Two 3x3 convs, each followed by BatchNorm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class POCUSKit(nn.Module):
    """Three-level U-Net: in_ch -> base -> 2*base -> 4*base, then back up with skips.

    ``in_ch=2`` accepts ``[intensity, gradient]`` stacks; the shipped weights use
    ``in_ch=1``.
    """

    def __init__(self, base: int = 16, out: int = 1, in_ch: int = 1):
        super().__init__()
        self.e1 = conv_block(in_ch, base)
        self.e2 = conv_block(base, base * 2)
        self.e3 = conv_block(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.d2 = conv_block(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.d1 = conv_block(base * 2, base)
        self.out = nn.Conv2d(base, out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


_PREFIX_MAP = {
    "up3": "u2",   # decoder transpose conv, 4*base -> 2*base
    "d3": "d2",    # decoder block, 4*base -> 2*base
    "up2": "u1",   # decoder transpose conv, 2*base -> base
    "d2": "d1",    # decoder block, 2*base -> base
    "head": "out",  # 1x1 classifier
}


def remap_state_dict(state: dict) -> dict:
    """Normalise every historical key layout to this module's naming.

    Two layouts exist in the wild:

    * legacy (``up3`` / ``d3`` / ``up2`` / ``d2`` / ``head``) — the four
      project heads; renamed through ``_PREFIX_MAP``.
    * current (``u2`` / ``d2`` / ``u1`` / ``d1`` / ``out``) — the cardiac
      head; only the ``.f.`` wrapper has to be stripped.

    The layout is detected from the presence of a legacy-only key, so a
    current-layout checkpoint never gets its ``d2`` renamed to ``d1``.
    """
    legacy = any(k.startswith(("up3.", "d3.")) for k in state)
    out = {}
    for key, value in state.items():
        key = key.replace(".f.", ".")          # module-wrapped Conv -> Sequential
        if legacy:
            head, _, rest = key.partition(".")
            head = _PREFIX_MAP.get(head, head)  # rename the top-level module
            key = f"{head}.{rest}" if rest else head
        out[key] = value
    return out


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(path: str, map_location="cpu"):
    """Load a checkpoint and return ``(model_in_eval_mode, meta_dict)``.

    Accepts a raw state_dict, or a dict with one of ``state`` / ``state_dict``
    / ``model`` plus optional ``base`` / ``sz`` metadata. Channel count is
    inferred from the last 1x1 conv so ``out=1`` (mask) and ``out=3``
    (landmark heatmaps) checkpoints both load.
    """
    blob = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(blob, dict) and any(k in blob for k in ("state", "state_dict", "model")):
        state = blob.get("state") or blob.get("state_dict") or blob["model"]
        meta = {k: v for k, v in blob.items() if k not in ("state", "state_dict", "model")}
    else:
        state, meta = blob, {}

    state = remap_state_dict(state)
    # The training script nests hyper-parameters under cfg; older checkpoints put
    # them at the top level. Accept both, or a different base cannot load.
    cfg = meta.get("cfg") if isinstance(meta.get("cfg"), dict) else {}
    base = int(meta.get("base", cfg.get("base", 16)))
    out_ch = int(state["out.weight"].shape[0])
    model = POCUSKit(base=base, out=out_ch)
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:      # explain a shape mismatch instead of dumping size mismatches
        raise ValueError(
            f"checkpoint does not match the architecture ({exc.__class__.__name__}): {path}\n"
            f"inferred base={base}, out={out_ch}; the usual causes are a checkpoint trained "
            "with another base or input-channel count, or a truncated file. Inspect cfg with "
            "torch.load(path) or rebuild a model with the same structure as the weights."
        ) from None
    model.eval()
    meta.setdefault("base", base)
    meta.setdefault("out", out_ch)
    return model, meta
