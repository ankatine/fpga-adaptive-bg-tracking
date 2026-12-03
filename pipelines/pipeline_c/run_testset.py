"""Run the frozen parameters on the 13 CDnet test videos (in parallel) and build the results table.

Writes to --out:
    results.csv          one row per video: recall, precision, F-measure, ms/frame (mean, p95)
    results_summary.csv  mean F-measure per category and over all videos
    <category_video>/    the normal run.py outputs (masks, tracks.csv, timing.csv, ...)

Example:
    python run_testset.py --dataset C:/data/CDnet2014/dataset --out runs/test --jobs 8
"""
import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from cdnet_eval import evaluate

TEST_VIDEOS = [
    "baseline/highway", "baseline/pedestrians", "baseline/PETS2006",
    "intermittentObjectMotion/abandonedBox", "intermittentObjectMotion/parking",
    "intermittentObjectMotion/sofa", "intermittentObjectMotion/tramstop",
    "dynamicBackground/canoe", "dynamicBackground/fall", "dynamicBackground/fountain02",
    "shadow/busStation", "shadow/peopleInShade", "shadow/copyMachine",
]
HERE = os.path.dirname(os.path.abspath(__file__))


def run_video(video, dataset, out, params, debug_video):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    run_dir = os.path.join(out, video.replace("/", "_"))
    cmd = [sys.executable, os.path.join(HERE, "run.py"), "--input", os.path.join(dataset, video, "input"),
           "--out", run_dir, "--params", params]
    if debug_video:
        cmd.append("--debug-video")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, env=env)
    m = evaluate(os.path.join(dataset, video), os.path.join(run_dir, "masks"))
    with open(os.path.join(run_dir, "timing.csv")) as f:
        tot = np.array([float(r["total"]) for r in csv.DictReader(f)][5:])   # skip warm-up frames
    m["ms_mean"], m["ms_p95"] = float(tot.mean()), float(np.percentile(tot, 95))
    return video, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="runs/test")
    ap.add_argument("--params", default=os.path.join(HERE, "params.json"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--debug-video", action="store_true", help="also write debug.mp4 for every video")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from tune import warm_up_numba
    warm_up_numba()
    results = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_video, v, args.dataset, args.out, args.params, args.debug_video)
                for v in TEST_VIDEOS]
        for fut in as_completed(futs):
            v, m = fut.result()
            results[v] = m
            print(f"{v:42s} F = {m['f_measure']:.4f}   {m['ms_mean']:.1f} ms/frame")

    cols = ["recall", "precision", "f_measure", "specificity", "fpr", "fnr", "pwc", "ms_mean", "ms_p95"]
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "video"] + cols)
        for v in TEST_VIDEOS:
            cat, name = v.split("/")
            w.writerow([cat, name] + [round(results[v][c], 4) for c in cols])

    cats = {}
    for v in TEST_VIDEOS:
        cats.setdefault(v.split("/")[0], []).append(results[v]["f_measure"])
    with open(os.path.join(args.out, "results_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "videos", "mean_F"])
        print("\nmean F per category:")
        for cat, fs in cats.items():
            w.writerow([cat, len(fs), round(float(np.mean(fs)), 4)])
            print(f"  {cat:26s} {np.mean(fs):.4f}")
        overall = float(np.mean([results[v]["f_measure"] for v in TEST_VIDEOS]))
        w.writerow(["all", len(TEST_VIDEOS), round(overall, 4)])
        print(f"  {'all 13 videos':26s} {overall:.4f}")


if __name__ == "__main__":
    main()
