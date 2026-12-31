# Input contract: what you may pass in, and what breaks when you don't

This page answers three questions: **what is allowed**, **what error the rest
raises**, and **how to read that error**.  Every claim here is locked by
`tests/test_robustness.py` (break it and CI turns red).

## 1. What an image may be

| Form | Example | Notes |
|---|---|---|
| Path (str / Path) | `"data/open-hip-dysplasia/167854_0.png"` | Non-ASCII and spaces are fine; PNG/JPG/BMP/TIF |
| PIL image | `Image.open(...)` | Any mode; converted to grayscale internally |
| numpy array | `(H, W)` uint8 / uint16 / int16 / float | **Must be 2-D**; floats get min-max normalisation |

**Shape**: 2-D `(H, W)`; three channels `(H, W, 3)` and four `(H, W, 4)` are
converted to grayscale automatically; **4-D `(N, H, W, C)` is rejected** (with
"pass batch inputs one image at a time"), because batching distorts per-image
fields such as runtime and size.

**Values**:
- uint8 is used as is;
- any other integer or float is **min-max stretched to 0–255** (not clipped), so
  16-bit ultrasound and 0–1 floats both work;
- **NaN / Inf are rejected** (the error says how many pixels are broken),
  because `astype(uint8)` on NaN is undefined behaviour and silently yields 0.

**Size**: there is no lower bound, but a tiny image (8×8, 1×1) runs and means
nothing; the network always consumes 256×256.

## 2. Argument contract

| Argument | Valid range | When it is violated |
|---|---|---|
| `task` | `hip / hip_landmarks / head / thorax / heart` | `ValueError` listing the choices |
| `thr` | `0 < thr < 1` (default 0.5) | `ValueError`, noting that 0.5 is the default |
| `pixel_size_mm` | positive finite number (mm/pixel) | `ValueError`; `0`, negatives and `NaN` are rejected |
| `weights_dir` | a directory with the five `.pt` files | a missing file says "reinstall, the package is incomplete" |

> Why `thr` may not equal 1: `restore()` thresholds with `> thr*255`, so 1 gives
> an empty mask. That is a meaningless argument rather than an empty result, so
> it is rejected up front.

## 3. What the errors look like

Three kinds of error, all following one shape: **what went wrong + why + what to do**.

```
error: image not found: /tmp/nope.png
error: this is a directory, not an image: /tmp/robust
error: unrecognized image format: /tmp/fake.png; check that the extension matches the content
error: failed to read image: /tmp/trunc.png (image file is truncated); a truncated file or missing permissions is the usual cause
error: input contains 120000 NaN/Inf pixels; clean it before passing it in
error: thr must be in (0, 1), got 1.5; 0.5 is the default
error: cannot write JSON ([Errno 13] Permission denied: ...); check that the directory exists and is writable
```

On the command line the exit codes are **2** (argument/input problems), **1**
(internal errors or the script's own failure) and **0** (success).  A shell
script can therefore branch like this:

```bash
if pocuskit run --task hip --image "$f" --json out.json; then
  echo ok
elif [ $? -eq 2 ]; then
  echo "that frame is bad, skip it"
fi
```

## 4. The five most common traps

1. **Feeding a mask as if it were the frame**: HC18's `*_HC_Annotation.png` and
   Open Hip Dysplasia's `*_label.png` are PNGs too, and passing one gives the
   result for an all-black image. Filter by name first (`annotation|mask|label|_gt`).
2. **Handing a palette or 16-bit image in as 8-bit**: it runs, but contrast is
   stretched; convert to 8-bit yourself if you need the original contrast.
3. **Stacking a 4-D batch array**: being rejected is intentional. Call once per
   frame, or wrap the call in a loop that records per-frame runtime.
4. **Getting `pixel_size` backwards**: it is `mm/pixel`, not `pixel/mm`; the two
   are reciprocals, and swapping them is off by two orders of magnitude.
5. **Expecting a mask from `hip_landmarks`**: it returns `(result, None)`;
   do not treat that as a mask.

## 5. Verifying it yourself

```bash
python -m pytest tests/test_robustness.py -q     # edge cases
python -m pytest -q                              # full test suite
```

To add a new input format, add a row to this contract and a test — in that
order. The reverse leaves code that supports something nobody knows about.


## strict mode (recommended for batch work)

The default is best effort: when nothing is found it returns
`status="empty_mask"`, and a very low coverage still returns.  When the mask is
non-empty but no usable size comes out (for example a 1–9 pixel speck) it
returns `status="unmeasurable"` with `hc_px`/`diameter_px` at 0; `--strict`
counts both as failures.
For batch work you usually want **a failure to raise**, otherwise "ran but found
nothing" leaks into the results table:

```python
from pocuskit import StrictCheckError
from pocuskit.tasks import run_task

try:
    r = run_task(image=p, task="hip", strict=True, min_coverage=0.002)
except StrictCheckError as e:
    print("skip:", e)          # empty mask / low coverage / low landmark peak / non-positive size
else:
    use(r)
```

Older `except ValueError` handlers still catch it (`StrictCheckError` subclasses
`ValueError`).

CLI: `--strict`, `--min-coverage` (default 0.002), `--min-peak` (default 0.5,
landmark tasks only). When triggered it prints `error: strict: …` and **exits 2**.
