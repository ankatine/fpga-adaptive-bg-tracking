# Pipeline B – Middle memory (Researcher 2)

State: 3 bytes per pixel (225 KB, ~57 BRAM36).

1. Grayscale: Y = (77R + 150G + 29B) >> 8
2. Gaussian blur 3×3 (kernel [1 2 1; 2 4 2; 1 2 1] / 16)
3. Background: Running Average, 8.8 fixed point (16-bit)
4. Selective update: slower α (or freeze) under tracked objects
5. Threshold: per-pixel adaptive, |I − B| > max(T_min, 3D)
6. Illumination-change detector (fast relearning after a light change)
7. Morphology: 3×3 opening, then 3×3 closing
8. Connected components + area filter (OpenCV)
9. Tracker: Kalman filter + Hungarian assignment (IoU cost)
10. Release rule: fixed timeout (T_hold)

Put the code, `params.json` and `results/` (same layout as `pipeline_c/results/`) here.
