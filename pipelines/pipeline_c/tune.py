"""Tune Pipeline C on the CDnet tuning set, one parameter group at a time, in parallel.

For each group, every combination of its values is tried (other parameters stay at
their current best). All (combination x video) runs of a group are independent, so they
run in parallel on --jobs CPU cores. The combination with the highest mean F-measure
over the tuning videos is kept, then the next group is tuned. At the end the best
parameters are written to params_tuned.json. Rename it to params.json once you accept it.

Example:
    python tune.py --dataset C:/data/CDnet2014/dataset --out runs/tune --jobs 8
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from cdnet_eval import evaluate

TUNING_VIDEOS = [
    "baseline/office",
    "intermittentObjectMotion/streetLight",
    "intermittentObjectMotion/winterDriveway",
    "dynamicBackground/fountain01",
    "shadow/backdoor",
]

# Groups tuned in this order. Runs per group = product of its value counts.
GROUPS = [
    {"t_min": [35, 40, 45], "d_gain": [2, 3, 5], "d_shift_fg": [4, 7]},   # threshold    18 combinations
    {"stab_dynamic": [0.7, 0.85, 1.01]},                                   # 1.01 = rule off  3
]

HERE = os.path.dirname(os.path.abspath(__file__))


def run_one(p_file, video, dataset, run_dir):
    """One video with one parameter file -> F-measure. Runs in a worker process."""
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    subprocess.run([sys.executable, os.path.join(HERE, "run.py"),
                    "--input", os.path.join(dataset, video, "input"),
                    "--out", run_dir, "--params", p_file],
                   check=True, stdout=subprocess.DEVNULL, env=env)
    return evaluate(os.path.join(dataset, video), os.path.join(run_dir, "masks"))["f_measure"]


def score_many(trials, videos, dataset, out_dir, pool):
    """trials: list of (tag, params). Returns {tag: (mean F, {video: F})}."""
    os.makedirs(out_dir, exist_ok=True)
    futures = {}
    for tag, params in trials:
        p_file = os.path.join(out_dir, f"{tag}.json")
        with open(p_file, "w") as f:
            json.dump(params, f, indent=2)
        for v in videos:
            run_dir = os.path.join(out_dir, tag, v.replace("/", "_"))
            futures[pool.submit(run_one, p_file, v, dataset, run_dir)] = (tag, v)
    per = {tag: {} for tag, _ in trials}
    for fut in as_completed(futures):
        tag, v = futures[fut]
        per[tag][v] = fut.result()
    return {tag: (sum(d.values()) / len(d), d) for tag, d in per.items()}


def warm_up_numba():
    """Compile the CCL once before starting workers, so they share the cached build."""
    import numpy as np
    from ccl import single_pass_ccl
    z = np.zeros((4, 4), np.uint8)
    single_pass_ccl(z, z, z, z, z, z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="CDnet 'dataset' folder (contains baseline/, shadow/, ...)")
    ap.add_argument("--out", default="runs/tune")
    ap.add_argument("--params", default=os.path.join(HERE, "params.json"))
    ap.add_argument("--videos", nargs="*", default=TUNING_VIDEOS, help="override the tuning list")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="parallel runs (default: half the logical CPUs = physical cores)")
    args = ap.parse_args()

    with open(args.params) as f:
        best = json.load(f)
    warm_up_numba()
    t0 = time.time()
    print(f"running with {args.jobs} parallel jobs")

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        best_f, _ = score_many([("start", best)], args.videos, args.dataset, args.out, pool)["start"]
        print(f"start: mean F = {best_f:.4f}   ({time.time() - t0:.0f} s)")

        log_path = os.path.join(args.out, "tuning_log.csv")
        with open(log_path, "w", newline="") as log_file:
            log = csv.writer(log_file)
            log.writerow(["group", "params", "mean_F"] + args.videos)
            for g, group in enumerate(GROUPS, 1):
                names = list(group)
                trials, settings = [], {}
                for values in itertools.product(*(group[n] for n in names)):
                    tag = f"g{g}_" + "_".join(f"{n}{v}" for n, v in zip(names, values))
                    settings[tag] = dict(zip(names, values))
                    trials.append((tag, dict(best, **settings[tag])))
                results = score_many(trials, args.videos, args.dataset, args.out, pool)

                group_best = None
                for tag, trial in trials:                       # report in a fixed order
                    mean_f, per = results[tag]
                    log.writerow([g, settings[tag], round(mean_f, 4)] +
                                 [round(per[v], 4) for v in args.videos])
                    print(f"group {g} {settings[tag]}: mean F = {mean_f:.4f}")
                    if group_best is None or mean_f > group_best[0]:
                        group_best = (mean_f, trial)
                log_file.flush()
                if group_best[0] > best_f:
                    best_f, best = group_best
                print(f"after group {g}: best mean F = {best_f:.4f}  "
                      f"{({n: best[n] for n in names})}   ({time.time() - t0:.0f} s)")

    out_file = os.path.join(HERE, "params_tuned.json")
    with open(out_file, "w") as f:
        json.dump(best, f, indent=2)
    print(f"\nbest mean F = {best_f:.4f}; written to {out_file}")
    print(f"all trials: {log_path}   total time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
