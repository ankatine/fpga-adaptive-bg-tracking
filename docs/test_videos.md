# Shared CDnet 2014 videos

All three pipelines use exactly these lists. Tune on the tuning set only, freeze the
parameters, then run every test video once.

## Tuning set (5 videos, 10,934 frames)

| Category | Video | Frames |
|---|---|---|
| baseline | office | 2,050 |
| intermittentObjectMotion | streetLight | 3,200 |
| intermittentObjectMotion | winterDriveway | 2,500 |
| dynamicBackground | fountain01 | 1,184 |
| shadow | backdoor | 2,000 |

## Test set (13 videos, 29,486 frames)

| Category | Video | Frames |
|---|---|---|
| baseline | highway | 1,700 |
| baseline | pedestrians | 1,099 |
| baseline | PETS2006 | 1,200 |
| intermittentObjectMotion | abandonedBox | 4,500 |
| intermittentObjectMotion | parking | 2,500 |
| intermittentObjectMotion | sofa | 2,750 |
| intermittentObjectMotion | tramstop | 3,200 |
| dynamicBackground | canoe | 1,189 |
| dynamicBackground | fall | 4,000 |
| dynamicBackground | fountain02 | 1,499 |
| shadow | busStation | 1,250 |
| shadow | peopleInShade | 1,199 |
| shadow | copyMachine | 3,400 |

Not used: boats, cubicle (long); overpass, bungalows (spares).

## Rules

- `fps = 30`, processing at 320×240, masks written back at the original size.
- Score only the frames in each video's `temporalROI.txt`; ignore ground-truth values 85 and 170.
- Report per video: recall, precision, F-measure, ms per frame (mean, p95); then mean F per category and overall.
