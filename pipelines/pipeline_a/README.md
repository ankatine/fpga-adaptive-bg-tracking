# Pipeline A – Minimal memory (Researcher 1)

State: 1 byte per pixel (75 KB, ~19 BRAM36).

1. Grayscale: Y = (77R + 150G + 29B) >> 8
2. Gaussian blur 3×3 (kernel [1 2 1; 2 4 2; 1 2 1] / 16)
3. Background: approximate median (Σ-Δ), 8-bit, B moves ±1 per frame
4. Selective update: freeze the background under tracked objects
5. Threshold: global, |I − B| > T
6. Morphology: 3×3 opening, then 3×3 closing
7. Connected components + area filter (OpenCV)
8. Tracker: Kalman filter + Hungarian assignment (IoU cost)
9. Release rule: fixed timeout (T_hold)

Put the code, `params.json` and `results/` (same layout as `pipeline_c/results/`) here.
