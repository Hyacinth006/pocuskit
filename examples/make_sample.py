"""Generate a synthetic ultrasound-like frame for the quickstart.

No patient data: this is generated geometry + speckle, licensed with the repo
(MIT). It is only meant to show the API, never to be measured or reported.
"""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).with_name("sample_head.png")


def main(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    h, w = 540, 800
    img = np.zeros((h, w), np.float32)

    # tissue background: low-frequency blobs + speckle
    coarse = rng.normal(0, 1, (h // 40, w // 40)).astype(np.float32)
    coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    img += 28 + 10 * coarse + rng.normal(0, 7, (h, w))

    # skull: bright ring, dark interior, mid-grey brain texture
    cx, cy, ax, ay = 400, 270, 150, 115
    interior = np.zeros((h, w), np.uint8)
    cv2.ellipse(interior, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)
    brain = cv2.GaussianBlur(rng.normal(45, 14, (h, w)).astype(np.float32), (5, 5), 0)
    img[interior > 0] = brain[interior > 0]
    ring = np.zeros((h, w), np.uint8)
    cv2.ellipse(ring, (cx, cy), (ax, ay), 0, 0, 360, 255, 5)
    ring = cv2.GaussianBlur(ring, (9, 9), 2).astype(np.float32) / 255.0
    img = img * (1 - ring) + 235.0 * ring

    # shadow behind the skull and a soft gain falloff, like a sector frame
    yy, xx = np.mgrid[0:h, 0:w]
    img *= np.clip(1.15 - 0.45 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (w * h), 0.55, 1.1)
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(str(OUT), img)
    print(OUT)


if __name__ == "__main__":
    main()
