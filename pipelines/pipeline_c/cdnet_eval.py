"""Pixel-level CDnet 2014 metrics for one video.

Ground truth values: 0 static, 50 hard shadow, 85 outside ROI, 170 unknown motion, 255 motion.
50 counts as background (negative); 85 and 170 are ignored. Only frames inside
temporalROI.txt are scored.

Example:
    python cdnet_eval.py --video dataset/baseline/highway --results runs/c_highway/masks
"""
import argparse
import os

import cv2
import numpy as np


def evaluate(video_dir, results_dir):
    with open(os.path.join(video_dir, "temporalROI.txt")) as f:
        start, end = map(int, f.read().split()[:2])
    tp = fp = fn = tn = 0
    for n in range(start, end + 1):
        gt = cv2.imread(os.path.join(video_dir, "groundtruth", f"gt{n:06d}.png"), cv2.IMREAD_GRAYSCALE)
        res_path = os.path.join(results_dir, f"bin{n:06d}.png")
        if gt is None or not os.path.exists(res_path):
            continue
        res = cv2.imread(res_path, cv2.IMREAD_GRAYSCALE) > 127
        valid = (gt != 85) & (gt != 170)
        pos = gt == 255
        tp += int(np.count_nonzero(res & pos & valid))
        fp += int(np.count_nonzero(res & ~pos & valid))
        fn += int(np.count_nonzero(~res & pos & valid))
        tn += int(np.count_nonzero(~res & ~pos & valid))
    re = tp / (tp + fn) if tp + fn else 0.0
    pr = tp / (tp + fp) if tp + fp else 0.0
    return {
        "recall": re, "precision": pr,
        "f_measure": 2 * pr * re / (pr + re) if pr + re else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "fnr": fn / (tp + fn) if tp + fn else 0.0,
        "pwc": 100.0 * (fn + fp) / (tp + fn + fp + tn) if tp + fn + fp + tn else 0.0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="CDnet video folder (groundtruth/, temporalROI.txt)")
    ap.add_argument("--results", required=True, help="folder with binXXXXXX.png masks")
    a = ap.parse_args()
    for k, v in evaluate(a.video, a.results).items():
        print(f"{k:12s} {v:.4f}")
