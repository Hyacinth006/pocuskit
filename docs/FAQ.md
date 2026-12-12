# FAQ

## Installation

**Q: After `pip install .` I get `pocuskit: command not found`.**
A: It went into a different interpreter. Check with `python -m pocuskit tasks`, or
install with the same Python via `python -m pip install .`.

**Q: `ImportError: libGL.so.1`, or a missing dll on Windows.**
A: You have the GUI build of OpenCV. Use the headless one:
`pip install opencv-python-headless` (our extras already do).

**Q: `ModuleNotFoundError: cv2` when running `benchmarks/` or `train/`.**
A: They are optional dependencies: `pip install ".[bench]"` or `".[train]"`. The core
package does not need OpenCV.

## Inputs and errors

**Q: `unrecognized image format`, but the file is definitely a PNG.**
A: Usually a truncated download, or an extension that does not match the content. Run
`file xxx.png`; a page saved from a browser is sometimes HTML with a `.png` name.

**Q: `input contains N NaN/Inf pixels`.**
A: Something upstream divided or took a log without guarding for zero. Use
`np.nan_to_num` or recompute; do not expect the model to absorb it.

**Q: `thr must be in (0, 1)`.**
A: A threshold of 0 or 1 is meaningless (select everything or nothing). For "almost
everything", use 0.05, not 0.

**Q: Why can't `pixel_size_mm` be 0?**
A: It is millimetres per pixel, and 0 turns every physical measurement into 0. Pass
`None` if you do not know it, and the output keeps pixel values only.

## Results

**Q: Is `status: empty_mask` a bug?**
A: No. It means the model found no structure, which is common on the wrong view, on an
image that is too dark or too bright, or on a rotated frame. Run
`examples/run_all.py` to see whether the other heads produce anything.

**Q: Head circumference in millimetres differs from the hospital measurement by
10–30%.**
A: That is the measurement convention: we fit the ellipse to the segmented skull, while
the hospital number may follow a different protocol. See the comparability note in the
model card; the package guarantees comparability within one convention, not agreement
with a particular machine.

**Q: `hip_landmarks` returns `(result, None)`.**
A: The landmark head has no mask, only heatmap peaks. Treating it as a mask is what
raises the `NoneType` error.

## Development

**Q: Why does `tests/test_onnx.py` show as skipped?**
A: `onnx` is not installed. After `pip install ".[onnx]"` it runs for real.

**Q: I changed a checkpoint. Which files do I touch?**
A: `pocuskit/weights/*.pt`, `registry.json` (metric conventions), `DATA_LICENSE.md`
(data license) and `CHANGELOG.md`, then run `python scripts/check_repo.py`.
