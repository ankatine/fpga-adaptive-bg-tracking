# Pipeline C results

## Tuning (5 tuning videos)

| Round | Log | Best parameters | Best mean F |
|---|---|---|---|
| 1 | `tuning/round1_tuning_log.csv` | `tuning/round1_params_tuned.json` | 0.579 |
| 2 | `tuning/round2_tuning_log.csv` | `tuning/round2_params_tuned.json` | 0.578 (after code fixes for dynamic background and gain) |
| 3 | `tuning/round3_tuning_log.csv` | `tuning/round3_params_tuned.json` | 0.581, frozen as `../params.json` |

## Test set (13 videos, frozen parameters)

- `test_set/results.csv`: per video
- `test_set/results_summary.csv`: per category and overall (mean F 0.670)
- `test_set/tracks/`: tracker output of abandonedBox, parking and sofa, used for the stopped-object (AS1) analysis

| Category | Mean F |
|---|---|
| shadow | 0.824 |
| baseline | 0.819 |
| dynamicBackground | 0.717 |
| intermittentObjectMotion | 0.406 |
| **All 13** | **0.670** |
