# Checkpoint and data licenses

The code under `pocuskit/` in this repository is MIT. **The checkpoints are not**:
each inherits the terms of the data it was trained on, listed below separately. Use
each one under its own terms.

| Checkpoint | Training data | Data license | Permitted use of the checkpoint |
|---|---|---|---|
| `hip_box.pt` | Open Hip Dysplasia (Radiopaedia subset, 157 frames, 14 patients) | CC BY-NC-SA 3.0 | Research, non-commercial; derivatives must share the license |
| `hip_kp.pt` | same as above | CC BY-NC-SA 3.0 | Research, non-commercial; derivatives must share the license |
| `head_ellipse.pt` | HC18 training set (999 images) | **CC BY 4.0** | Commercial use allowed with attribution (note below) |
| `fetal_thorax_box.pt` | FOCUS (200 frames) | CC BY 4.0 | Commercial use allowed with attribution |
| `fetal_cardiac.pt` | same as above | CC BY 4.0 | Commercial use allowed with attribution |

Those three rows cover all of the training data for the five checkpoints, and the
`training_data` field in `registry.json` is the authority. None of the five was
trained on any other cardiac dataset, including HMC-QU.

The package-level SPDX expression is `MIT AND CC-BY-4.0 AND CC-BY-NC-SA-3.0`, which
means the wheel as a whole carries all three sets of terms, not that the code becomes
non-commercial. If you take only the code under `pocuskit/`, MIT still applies on its
own.

Commercial use: the two hip checkpoints are **CC BY-NC-SA 3.0**, so a commercial
deployment needs retraining on commercially usable data or a license from the original
authors. The head and fetal checkpoints are **CC BY 4.0**: commercial use is allowed
with attribution and a retained copy of the license.

Dataset sources:

- **Open Hip Dysplasia**: the Radiopaedia subset of `radoss-org/open-hip-dysplasia`,
  CC BY-NC-SA 3.0. Cite the Zenodo version DOI `10.5281/zenodo.16785185` (V2.0); the
  concept DOI `10.5281/zenodo.15086603` resolves to the same record. Note that the
  Zenodo record is licensed CC BY 4.0 while its Radiopaedia subset is CC BY-NC-SA 3.0,
  and this repository uses only that subset, so both hip checkpoints ship as NC-SA.
- **HC18**: van den Heuvel et al., *Automated measurement of fetal head circumference*,
  2018. The license follows the metadata of Zenodo record `10.5281/zenodo.1322001`:
  **CC BY 4.0**.
- **FOCUS**: Wu S, Zhang H, Ye T, Xie H, Zeng P, Sun Q, Wang P, Huang B, Du L, Wu G.
  *FOCUS: Four-chamber Ultrasound Image Dataset for Fetal Cardiac Biometric
  Measurement*. Zenodo record 14597550, CC BY 4.0.

This repository ships **no images** from those datasets, with one exception:
`docs/hero.png` and `docs/demo.gif` contain three HC18 frames (CC BY 4.0, attributed). Training entry
points are in `train/` and share the structure and the 256-pixel input of the shipped
checkpoints; retraining needs local data pointed to by `POCUSKIT_DATA`.
