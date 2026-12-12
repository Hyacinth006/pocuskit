"""Command line entry points: ``info`` / ``infer`` / ``run`` / ``tasks``."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import WEIGHTS_DIR
from .infer import predict_probs, restore
from .model import load_checkpoint, num_params
from .tasks import TASKS, list_tasks, run_task


def _registry() -> dict:
    path = WEIGHTS_DIR / "registry.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def cmd_info(args) -> None:
    reg = _registry()
    if not reg:
        print("registry.json not found next to the weights; the install may be incomplete",
              file=sys.stderr)
        sys.exit(1)
    width = max(len(name) for name in reg) + 2
    for name, meta in sorted(reg.items()):
        weight = WEIGHTS_DIR / f"{name}.pt"
        params = f"{num_params(load_checkpoint(str(weight))[0]):,}" if weight.exists() else "missing"
        print(f"{name:<{width}}{meta['task']:<32}out={meta['out']}  params={params:<10}{meta['data_license']}")


def cmd_tasks(args) -> None:
    for name, meta in list_tasks().items():
        print(f"{name:<15}{meta['checkpoint']:<22}{meta['channels']}")


def _weight_names() -> str:
    names = sorted(p.stem for p in WEIGHTS_DIR.glob("*.pt"))
    return ", ".join(names) + " (a task name also works with --model, e.g. head/heart/hip)"


def _resolve_weights(explicit, model: str) -> str:
    """--weights wins; otherwise map a task name or a checkpoint name to a file under pocuskit/weights."""
    if explicit:
        return str(explicit)
    from .tasks import TASKS

    if model in TASKS:                      # task name -> official checkpoint
        return str(WEIGHTS_DIR / TASKS[model][0])
    cand = WEIGHTS_DIR / f"{model}.pt"
    if cand.exists():                       # checkpoint name, e.g. head_ellipse
        return str(cand)
    raise ValueError(f"unknown model {model!r}; available: {_weight_names()}")


def cmd_infer(args) -> None:
    if not (0.0 < float(args.thr) < 1.0):
        raise ValueError(f"thr must be in (0, 1), got {args.thr}; 0.5 is the default")
    weight = _resolve_weights(args.weights, args.model)
    try:
        model, meta = load_checkpoint(weight)
    except FileNotFoundError as exc:
        raise ValueError(f"checkpoint {weight} not found; available: {_weight_names()}") from exc
    size = args.size or int(meta.get("sz") or 256)

    t0 = time.perf_counter()
    prob = predict_probs(model, args.image, size=size)
    dt = (time.perf_counter() - t0) * 1000

    if prob.ndim == 3:
        if not 0 <= int(args.channel) < prob.shape[0]:
            raise ValueError(
                f"--channel {args.channel} is out of range: {Path(weight).name} outputs only "
                f"{prob.shape[0]} channel(s) (0 to {prob.shape[0] - 1})"
            )
        prob = prob[args.channel]
    elif int(args.channel) != 0:
        raise ValueError(
            f"--channel {args.channel} does not apply: {Path(weight).name} is a single-channel checkpoint"
        )
    src = Image.open(args.image)
    mask_full = restore(prob, (src.height, src.width), thr=args.thr)
    out = Path(args.out or "pocuskit_mask.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        Image.fromarray(mask_full).save(out)
    except OSError as exc:
        raise ValueError(f"cannot write mask ({exc}); check that the directory exists and is writable") from None
    print(f"weights={Path(weight).name}  size={size}  {dt:.1f} ms  "
          f"coverage={float((mask_full > 0).mean()):.3f}  -> {out}")


def _overlay(src_path: str, mask: np.ndarray, dst: Path) -> None:
    # Go through load_gray rather than PIL.convert("L"), so 16-bit ultrasound
    # frames keep the same grayscale layout as at inference time
    from .preprocess import load_gray

    gray = np.asarray(load_gray(src_path))
    rgb = np.stack([gray] * 3, axis=-1)
    sel = mask > 0
    rgb[sel] = (rgb[sel] * 0.45 + np.array([31, 122, 110]) * 0.55).astype(np.uint8)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(dst)


def cmd_run(args) -> None:
    want_mask = bool(args.mask or args.overlay)
    out = run_task(
        args.image,
        task=args.task,
        thr=args.thr,
        crop=args.crop,
        pixel_size_mm=args.pixel_size,
        return_mask=want_mask,
        strict=args.strict,
        min_coverage=args.min_coverage,
        min_peak=args.min_peak,
    )
    result, mask = out if want_mask else (out, None)

    # Landmark tasks have no mask: if the user asked for a file we must fail
    # rather than silently write nothing
    if mask is None and (args.mask or args.overlay):
        raise ValueError(
            f"task {args.task} has no mask (heatmaps only), so --mask/--overlay cannot be "
            "written; drop those flags or use --task head/hip/heart/thorax"
        )

    try:
        if mask is not None and args.mask:
            dst = Path(args.mask)
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(dst)
            result["mask_path"] = str(dst)
        if mask is not None and args.overlay:
            _overlay(args.image, mask, Path(args.overlay))
            result["overlay_path"] = args.overlay
    except OSError as exc:
        raise ValueError(f"cannot write the result file ({exc}); check that the directory exists and is writable") from None

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.json and args.json not in ("-", "none"):
        try:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(text, encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"cannot write JSON ({exc}); check that the directory exists and is writable") from None
    if args.json != "none":
        print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pocuskit", description="117K-parameter U-Net task heads for ultrasound")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="list bundled weights and parameter counts")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("tasks", help="list task names usable with `run`")
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("infer", help="run one image through one checkpoint (mask only)")
    p.add_argument("--model", default="hip_box")
    p.add_argument("--weights")
    p.add_argument("--image", required=True)
    p.add_argument("--out")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--channel", type=int, default=0, help="channel for multi-output heads")
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("run", help="end-to-end: image -> mask + measurements + JSON")
    p.add_argument("--task", required=True, choices=sorted(TASKS))
    p.add_argument("--image", required=True)
    p.add_argument("--json", default="-", help="'-' prints, a path writes, 'none' silences")
    p.add_argument("--mask")
    p.add_argument("--overlay")
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--pixel-size", type=float, default=None, help="mm per pixel, enables mm output")
    p.add_argument("--crop", action="store_true", help="crop the black fan border before inference")
    p.add_argument("--strict", action="store_true",
                   help="fail (exit 2) when the result is empty/too small instead of returning it")
    p.add_argument("--min-coverage", type=float, default=0.002,
                   help="with --strict: minimum coverage, below which it fails (default 0.002)")
    p.add_argument("--min-peak", type=float, default=0.5,
                   help="with --strict: minimum landmark confidence (default 0.5)")
    p.set_defaults(func=cmd_run)

    args = ap.parse_args(argv)
    try:
        args.func(args)
    except ValueError as exc:          # input/argument problems: a readable line, no traceback
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
