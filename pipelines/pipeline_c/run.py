"""Run Pipeline C on a video file or a folder of frames (e.g. CDnet 'input/').

Outputs in --out:
    masks/binXXXXXX.png   mask per frame, resized back to the input size (CDnet naming)
    tracks.csv            frame, id, x, y, w, h, state, release_reason (input-size pixels)
    timing.csv            milliseconds per stage per frame
    params.json           exact parameters used
    debug.mp4             optional (--debug-video): frame + boxes | mask

Example:
    python run.py --input dataset/baseline/highway/input --out runs/c_highway
"""
import argparse
import csv
import glob
import json
import os
import time

import cv2
import numpy as np

from pipeline import PipelineC
from tracker import Tracker, STATIONARY, RELEASED, COASTING


def frame_source(path):
    """Yields (frame_number starting at 1, BGR image)."""
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "*"))
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        for i, f in enumerate(files, 1):
            yield i, cv2.imread(f, cv2.IMREAD_COLOR)
    else:
        cap = cv2.VideoCapture(path)
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            i += 1
            yield i, img
        cap.release()


COLORS = {"moving": (0, 200, 0), STATIONARY: (0, 165, 255), COASTING: (160, 160, 160),
          RELEASED: (0, 0, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="video file or folder of frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default=os.path.join(os.path.dirname(__file__), "params.json"))
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--debug-video", action="store_true")
    args = ap.parse_args()

    with open(args.params) as f:
        p = json.load(f)
    W, H = p["width"], p["height"]
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)
    with open(os.path.join(args.out, "params.json"), "w") as f:
        json.dump(p, f, indent=2)

    pipe = PipelineC(p)
    trk = Tracker(p)
    f_tracks = open(os.path.join(args.out, "tracks.csv"), "w", newline="")
    f_timing = open(os.path.join(args.out, "timing.csv"), "w", newline="")
    w_tracks = csv.writer(f_tracks)
    w_tracks.writerow(["frame", "id", "x", "y", "w", "h", "state", "release_reason"])
    w_timing = None
    video = None

    for n, bgr in frame_source(args.input):
        if args.max_frames and n > args.max_frames:
            break
        h0, w0 = bgr.shape[:2]
        sx, sy = w0 / W, h0 / H
        small = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        mask, blobs = pipe.process(rgb)
        t0 = time.perf_counter()
        trk.update(blobs, hold_release=pipe.hold_release)
        pipe.set_protected_boxes(trk.protected_boxes(W, H))
        t_track = (time.perf_counter() - t0) * 1000.0

        big_mask = cv2.resize(mask, (w0, h0), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(args.out, "masks", f"bin{n:06d}.png"), big_mask)

        rows = trk.report()
        for tid, x, y, w, h, state, reason in rows:
            w_tracks.writerow([n, tid, round(x * sx, 1), round(y * sy, 1),
                               round(w * sx, 1), round(h * sy, 1), state, reason])

        tm = dict(pipe.timing)
        tm["tracker"] = t_track
        tm["total"] = sum(tm.values())
        if w_timing is None:
            w_timing = csv.writer(f_timing)
            w_timing.writerow(["frame"] + list(tm.keys()))
        w_timing.writerow([n] + [round(v, 3) for v in tm.values()])

        if args.debug_video:
            vis = small.copy()
            for tid, x, y, w, h, state, _ in rows:
                c = COLORS.get(state, (255, 255, 255))
                cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)), c, 1)
                cv2.putText(vis, f"{tid}", (int(x), int(y) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c, 1)
            pane = np.hstack([vis, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
            if video is None:
                video = cv2.VideoWriter(os.path.join(args.out, "debug.mp4"),
                                        cv2.VideoWriter_fourcc(*"mp4v"), p["fps"], (2 * W, H))
            video.write(pane)

        if n % 100 == 0:
            print(f"frame {n}: {len(blobs)} blobs, {len(rows)} tracks, {tm['total']:.1f} ms")

    f_tracks.close()
    f_timing.close()
    if video is not None:
        video.release()


if __name__ == "__main__":
    main()
