# FPGA-Based Adaptive Background Modeling for Real-Time Multi-Object Tracking

[![Pipeline C demo](https://img.youtube.com/vi/-KNS56vyirI/hqdefault.jpg)](https://www.youtube.com/watch?v=-KNS56vyirI)

[Watch the demo on YouTube](https://youtu.be/-KNS56vyirI)

*Demo (2 min): left, input with tracks (green moving, orange stationary, red released); right, foreground mask. Test videos: CDnet 2014.*

TÜBİTAK 2209-A graduation project. A background-subtraction and multi-object tracking
pipeline at 320×240, 30 FPS, designed for a Zynq-7020 (PYNQ-Z2): pixel stages in the PL
(FPGA), blob extraction and tracking on the PS (ARM). The research contribution is a
**selective background update driven by the tracker**, so stopped objects are not learned
into the background (AS1) while permanent scene changes still are (AS2).

## Current status

| Step | Status |
|---|---|
| Proposal | Done (`docs/proposal/`) |
| Algorithm selection and initial pipeline design | Done (`docs/design/`) |
| Three candidate pipelines defined: A (minimal memory), B (middle), C (maximal on-chip) | Done |
| Pipeline A: Python model | In progress (Researcher 1) |
| Pipeline B: Python model | In progress (Researcher 2) |
| Pipeline C: Python model, tuning, CDnet test set | **Done**: mean F 0.67 on 13 test videos, 6–10 ms/frame |
| Compare A, B, C on the same test set and choose one | Next |
| HLS implementation of the chosen pipeline on the PYNQ-Z2 | Later |

## Repository layout

```
docs/
  proposal/        TÜBİTAK 2209-A proposal
  design/          initial pipeline design v1 (professor and team versions)
  pipeline_c/      Pipeline C design and results (professor version)
  LINKS.md         the working documents (algorithm guide, team split, technical docs)
  test_videos.md   the shared CDnet tuning and test lists
pipelines/
  pipeline_a/      minimal memory (Researcher 1)
  pipeline_b/      middle memory (Researcher 2)
  pipeline_c/      maximal memory (Researcher 3): code, parameters, results
```

Each pipeline is written independently, from scratch, by its owner. Shared between them
are only the written specification, the test videos and the evaluation rules.

## Dataset

CDnet 2014 (changedetection.net). Not stored in this repository because of its size;
download it and keep it outside the repo (for example `videoinputs/`, which is ignored).
The videos used are listed in `docs/test_videos.md`.

## Quick start (Pipeline C)

```bash
cd pipelines/pipeline_c
pip install numpy opencv-python scipy numba
python test_pipeline.py
python run_testset.py --dataset <path-to-CDnet-dataset> --out runs/test --jobs 8
```

See `pipelines/pipeline_c/README.md` for all commands.
