"""Builds a small CDnet-style test video (input/, groundtruth/, temporalROI.txt).

Scenario, 900 frames at 30 FPS (30 s), 320x240:
    O1  walks left to right, frames 80-220                      -> must be tracked
    O2  enters at frame 120, stops at ~frame 205, stays to the end -> must stay detected (AS1)
    O3  is in the scene from the start and removed at frame 300   -> its ghost must be released (AS2)
    Lighting: global brightness +20% from frame 600              -> must not flood the mask (D4)
Ground truth marks O1 and O2 only (a ghost is not a real object).

Example:  python make_synthetic.py --out data/synthetic
"""
import argparse
import os

import cv2
import numpy as np

W, H, N = 320, 240, 900


def textured_patch(rng, h, w, base):
    patch = np.empty((h, w, 3), np.float32)
    patch[:] = base
    patch += rng.normal(0, 18, (h, w, 1))
    patch[:2] = patch[-2:] = patch[:, :2] = patch[:, -2:] = np.array(base) * 0.4   # dark outline
    return patch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    out = ap.parse_args().out
    os.makedirs(os.path.join(out, "input"), exist_ok=True)
    os.makedirs(os.path.join(out, "groundtruth"), exist_ok=True)
    rng = np.random.default_rng(1)

    yy, xx = np.mgrid[0:H, 0:W]
    bg = np.empty((H, W, 3), np.float32)
    bg[..., 0] = 90 + 40 * xx / W
    bg[..., 1] = 110 + 30 * yy / H
    bg[..., 2] = 100
    bg += cv2.GaussianBlur(rng.normal(0, 25, (H, W, 1)).astype(np.float32), (0, 0), 3)[..., None]

    o1 = textured_patch(rng, 50, 30, (40, 60, 200))
    o2 = textured_patch(rng, 40, 28, (200, 180, 40))
    o3 = textured_patch(rng, 40, 30, (60, 200, 60))

    for n in range(1, N + 1):
        img = bg.copy()
        gt = np.zeros((H, W), np.uint8)
        if n <= 300:                                     # O3, removed at frame 300
            img[150:190, 40:70] = o3
        if 80 <= n <= 220:                               # O1 walks right
            x = -30 + 2 * (n - 80)
            x0, x1 = max(x, 0), min(x + 30, W)
            if x1 > x0:
                img[50:100, x0:x1] = o1[:, x0 - x:x1 - x]
                gt[50:100, x0:x1] = 255
        if n >= 120:                                     # O2 walks left, then stops at x=150
            x = max(150, W - 2 * (n - 120))
            x1 = min(x + 28, W)
            img[150:190, x:x1] = o2[:, :x1 - x]
            gt[150:190, x:x1] = 255
        if n >= 600:
            img *= 1.2                                   # lighting change
        img += rng.normal(0, 3, img.shape)               # sensor noise
        cv2.imwrite(os.path.join(out, "input", f"in{n:06d}.jpg"),
                    np.clip(img, 0, 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(out, "groundtruth", f"gt{n:06d}.png"), gt)

    with open(os.path.join(out, "temporalROI.txt"), "w") as f:
        f.write(f"61 {N}\n")


if __name__ == "__main__":
    main()
