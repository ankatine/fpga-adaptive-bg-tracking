"""Self-checks for the common stages and the single-pass CCL.

Run:  python -m pytest -q test_pipeline.py     (or: python test_pipeline.py)
"""
import cv2
import numpy as np

from stages import to_gray, blur3, open_close
from ccl import single_pass_ccl, F_MINX, F_MAXX, F_MINY, F_MAXY, F_AREA, F_SX, F_SY


def test_gray_self_check():
    px = np.array([[[200, 100, 50]]], np.uint8)
    assert to_gray(px)[0, 0] == 124


def test_blur_self_check():
    img = np.full((5, 5), 100, np.uint8)
    img[2, 2] = 140
    assert blur3(img)[2, 2] == 110


def test_morphology_removes_isolated_pixel():
    m = np.zeros((9, 9), bool)
    m[4, 4] = True
    assert not open_close(m).any()


def _ccl_blobs(mask):
    z = np.zeros_like(mask, np.uint8)
    feat = single_pass_ccl(mask.astype(np.uint8), z, z, z, z, z)
    return sorted((int(f[F_MINX]), int(f[F_MINY]), int(f[F_MAXX] - f[F_MINX] + 1),
                   int(f[F_MAXY] - f[F_MINY] + 1), int(f[F_AREA]),
                   round(f[F_SX] / f[F_AREA], 6), round(f[F_SY] / f[F_AREA], 6)) for f in feat)


def _opencv_blobs(mask):
    n, _, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return sorted((int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3]), int(st[i, 4]),
                   round(float(cen[i, 0]), 6), round(float(cen[i, 1]), 6)) for i in range(1, n))


def test_ccl_matches_opencv_random():
    rng = np.random.default_rng(0)
    for density in (0.05, 0.3, 0.5, 0.7):
        for _ in range(20):
            mask = rng.random((240, 320)) < density
            assert _ccl_blobs(mask) == _opencv_blobs(mask)


def test_ccl_matches_opencv_hard_shapes():
    m = np.zeros((60, 80), bool)
    m[10:40, 10:13] = m[10:40, 30:33] = m[37:40, 10:33] = True       # U shape
    for x in range(40, 76, 6):                                        # W / comb shape
        m[5:50, x] = True
    m[48:50, 40:76] = True
    for k in range(25):                                               # diagonal chain (8-conn.)
        m[30 + k // 2, 45 + k] = True
    assert _ccl_blobs(m) == _opencv_blobs(m)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
