"""Train a POCUSKit task head from scratch (CPU is enough for these sizes).

The loss, optimiser and 256x256 squashed resize match the scripts that produced
the shipped weights, so ``--task hip --epochs 30`` on Open Hip Dysplasia lands in the same
ballpark (Dice ~0.95) as ``hip_box.pt``.

    python train/train.py --task hip  --data /path/to/open-hip-dysplasia --out /tmp/hip_box.pt
    python train/train.py --task head --data /path/to/HC18 --out /tmp/head_ellipse.pt

The checkpoint is written as ``{"state_dict": ..., "cfg": ...}`` so
``pocuskit.load_checkpoint`` reads it unchanged; pass its directory as
``weights_dir`` to ``run_task`` to evaluate it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pocuskit.model import POCUSKit  # noqa: E402

try:  # python -m train.train
    from train.dataset import LAYOUTS, SegPairs, find_pairs, split_pairs  # noqa: E402
except ModuleNotFoundError:  # python train/train.py (script dir shadows the package)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset import LAYOUTS, SegPairs, find_pairs, split_pairs  # noqa: E402


def dice_np(p: np.ndarray, g: np.ndarray, eps: float = 1e-6) -> float:
    return float((2 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps))


def evaluate(model, loader, device) -> dict:
    model.eval()
    scores = []
    with torch.no_grad():
        for x, y in loader:
            pr = torch.sigmoid(model(x.to(device)))[:, 0].cpu().numpy()
            for i in range(pr.shape[0]):
                scores.append(dice_np((pr[i] > 0.5).astype(np.float32), y[i, 0].numpy()))
    model.train()
    return {"dice_median": round(float(np.median(scores)), 4),
            "dice_mean": round(float(np.mean(scores)), 4),
            "n": len(scores)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(LAYOUTS))
    ap.add_argument("--data", required=True, help="dataset root searched recursively for image/mask pairs")
    ap.add_argument("--out", required=True, help="checkpoint path, e.g. runs/hip_box.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--split-by", choices=("patient", "file"), default="patient")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="use the first N pairs (smoke tests)")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layout = LAYOUTS[args.task]

    pairs = find_pairs(args.data, layout["mask_suffix"])
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        sys.exit(f"no image/mask pairs under {args.data} (expected mask suffix {layout['mask_suffix']})")
    tr_pairs, va_pairs = split_pairs(pairs, args.val_frac, args.split_by, args.seed)
    if not va_pairs:
        sys.exit("empty validation split; raise --val-frac")

    ds_tr = SegPairs(tr_pairs, layout["mask_mode"], args.size, augment=True)
    ds_va = SegPairs(va_pairs, layout["mask_mode"], args.size, augment=False)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                                        num_workers=args.workers, drop_last=len(ds_tr) > args.batch)
    dl_va = torch.utils.data.DataLoader(ds_va, batch_size=args.batch, num_workers=args.workers)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    model = POCUSKit(base=args.base, out=1).to(device)
    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"{args.task}: {len(tr_pairs)} train / {len(va_pairs)} val, {device}, "
          f"{sum(p.numel() for p in model.parameters())} params")

    best, history = -1.0, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, seen = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            logit = model(x)
            p = torch.sigmoid(logit)
            dice_loss = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            loss = bce(logit, y) + dice_loss.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * x.shape[0]
            seen += x.shape[0]
        val = evaluate(model, dl_va, device)
        row = {"epoch": ep, "loss": round(tot / max(seen, 1), 4), **val,
               "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(f"  ep{ep:>3}  loss {row['loss']:.4f}  val Dice {val['dice_median']:.4f}  ({row['sec']:.0f}s)", flush=True)
        if val["dice_median"] > best:
            best = val["dice_median"]
            torch.save({"state_dict": model.state_dict(),
                        "cfg": {"task": args.task, "base": args.base, "size": args.size,
                                "epochs": ep, "val_dice_median": best, "seed": args.seed,
                                "data": str(args.data)}}, out)

    print(f"\nbest val Dice median {best:.4f} -> {out}  ({time.time() - t0:.0f}s)")
    (out.with_suffix(".log.json")).write_text(
        json.dumps({"args": vars(args), "history": history, "best": best}, indent=1, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    main()
