# Pipeline C – Maximal memory (Researcher 3)

Bit-exact Python model of the maximal on-chip pipeline. Pixel stages use integer
arithmetic only (shifts, no floats), so they define exactly what the HLS hardware
must produce. Raster-order loops (connected components) use Numba for speed.

## Parameters

`params.json` holds the **frozen, tuned** parameters used for the test-set results
(three tuning rounds, see `results/README.md`). `params_default.json` holds the starting
values before tuning. Do not change `params.json` after the test run.

## Setup

```bash
pip install numpy opencv-python scipy numba
```

## Quick start

```bash
python test_pipeline.py                                    # self-checks + CCL vs OpenCV
python make_synthetic.py --out data/synthetic              # 30 s test video with ground truth
python run.py --input data/synthetic/input --out runs/c_synthetic --debug-video
python cdnet_eval.py --video data/synthetic --results runs/c_synthetic/masks
```

On CDnet: `python run.py --input dataset/baseline/highway/input --out runs/c_highway`,
then `python cdnet_eval.py --video dataset/baseline/highway --results runs/c_highway/masks`.

## Tuning on the CDnet tuning set

```bash
python tune.py --dataset C:/data/CDnet2014/dataset --out runs/tune --jobs 8
```

Runs the 5 tuning videos for each parameter combination, one group at a time
(threshold, then background, then release rules; 24 combinations in total), and keeps
the combination with the best mean F-measure. Writes `params_tuned.json` and
`runs/tune/tuning_log.csv` with every trial. Check the log, then rename
`params_tuned.json` to `params.json` and freeze it before running the test set.
Runs in parallel on `--jobs` cores (default: half the logical CPUs); results are identical to a serial run. edit `GROUPS` in
`tune.py` to change which values are tried.

## Running the test set (after tuning is frozen)

```bash
python run_testset.py --dataset C:/data/CDnet2014/dataset --out runs/test --jobs 8
```

Runs the 13 test videos in parallel with `params.json` and writes `results.csv`
(per video) and `results_summary.csv` (mean F per category and overall).

## Files and the 12 operations

| # | Operation | Where in the code |
|---|---|---|
| 1 | Grayscale, Y = (77R + 150G + 29B) >> 8 | `stages.to_gray` |
| 2 | Gaussian blur 3×3 | `stages.blur3` |
| 3 | Dual-rate Running Average (slow 8.8, fast 8.4) | `pipeline.PipelineC.process` |
| 4 | Static counter, 4 bits per pixel | `pipeline.PipelineC.process` |
| 5 | Selective update on the slow model (PROTECT / ABSORB boxes) | `pipeline.PipelineC.process` |
| 6 | Adaptive threshold, abs(I − B) > max(T_min, 3D) | `pipeline.PipelineC.process` |
| 7 | Illumination detector + gain compensation | `pipeline.PipelineC.process` |
| 8 | Morphology, 3×3 opening then closing | `stages.open_close` |
| 9 | Single-pass connected components with blob features | `ccl.single_pass_ccl` |
| 10 | Edge test (Sobel + mask boundary) | `stages.sobel_edges`, `stages.mask_boundary` |
| 11 | Kalman + Hungarian (IoU, Mahalanobis gating, histogram cost) | `tracker.Tracker` |
| 12 | Evidence-based release (stability + edge coefficient) | `tracker.Tracker._update_state` |

Other files: `blobs.py` (Blob and Box types), `params.json` (all parameters),
`run.py` (runner, writes outputs), `cdnet_eval.py` (pixel metrics),
`make_synthetic.py` (test video), `test_pipeline.py` (tests), `tune.py` (parameter tuning), `run_testset.py` (test-set results).

## Outputs of `run.py`

| File | Content |
|---|---|
| `masks/binXXXXXX.png` | Mask per frame, resized back to the input size (CDnet naming) |
| `tracks.csv` | frame, id, x, y, w, h, state, release_reason (input-size pixels) |
| `timing.csv` | Milliseconds per stage per frame |
| `params.json` | Parameters used for the run |
| `debug.mp4` | With `--debug-video`: frame with track boxes, next to the mask |

Track colours in `debug.mp4`: green moving, orange stationary, grey coasting, red released.

## How the release rule works

A stationary track is handed back to the background (ABSORB box: fast learning in
that region for `absorb_frames` frames) when one of these holds:

- **dynamic:** after `dynamic_min_frames` (2 s) of being stationary, its smoothed stability
  (share of pixels the fast model still sees changing) stays above `stab_dynamic`.
  Water, leaves and flicker keep changing in place; a stopped object does not.
- **ghost:** most of its pixels are static (counter ≥ `counter_static`) **and** its edge
  coefficient (share of mask-boundary pixels lying on image edges, smoothed over time)
  is below `eco_ghost`. A real object has edges along its outline; a ghost does not.
- **timeout:** it has been stationary for `t_hold_max_s` seconds (permanent scene change).

Otherwise it stays protected, so a stopped object keeps its ID. Release decisions are
paused for 2 × `illum_frames` frames after a lighting change (detector trigger or a gain
jump larger than `gain_jump_q8`).

## Results on the synthetic test video (320×240, 900 frames)

| Check | Result |
|---|---|
| CCL vs OpenCV (80 random masks + U/W/diagonal shapes) | Identical boxes, areas, centroids |
| Walking object | Tracked with one ID |
| Object that stops for ~22 s | Same ID for the whole stop (stationary) |
| Ghost left by a removed object | Released as "ghost" 3.3 s after removal |
| Lighting change (+20%) | No false track; F-measure drops for ~2 s, then recovers |
| Overall F-measure (CDnet rules) | 0.84 (0.86 with `k_protect = 0`, i.e. freeze) |
| Time per frame on this machine | ~4.3 ms mean, 5.5 ms p95 (after Numba warm-up) |

The synthetic video is a smoke test, not a benchmark: real numbers come from CDnet
and our own D1–D6 recordings.

## Known limitations / next steps

- Parameters are starting values; tune on validation videos, then freeze `params.json`.
- The stopped object is absorbed slowly under `k_protect = 10` (recall drops from 0.80
  to 0.73 over ~20 s). Compare with `k_protect = 0` (freeze) during tuning.
- During a lighting change the mask is noisy for ~2 s; the illumination detector only
  suppresses frame-sized blobs. The per-frame gain is computed outside tracked boxes.
- Software CCL sizes the merge table for the worst case; the hardware version must
  recycle labels per row (Bailey & Johnston).
- If Pipeline C wins the comparison: port stages 1–10 to C++ with `ap_uint`/`ap_fixed`
  types, keeping this model as the golden reference.
