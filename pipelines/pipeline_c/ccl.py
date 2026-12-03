"""Stage 9. Single-pass connected-component analysis (Bailey-Johnston style).

The image is scanned once in raster order. Only two rows of labels are kept
(previous and current); no label image is stored. When two labels meet, they
are merged in an equivalence (merge) table and their features are combined
right away, so every blob's features are complete at the end of the frame.

This mirrors the planned hardware block. One simplification for software: the
merge table is sized for the worst case instead of recycling labels per row.

Features per blob (columns of the returned array):
    0 min_x   1 max_x   2 min_y   3 max_y   4 area   5 sum_x   6 sum_y
    7 static pixels      8 moving pixels
    9 mask-edge pixels   10 mask-edge pixels that match an image edge
    11..18  8-bin gray histogram (gray >> 5)
"""
import numpy as np
from numba import njit

N_FEAT = 19
F_MINX, F_MAXX, F_MINY, F_MAXY, F_AREA, F_SX, F_SY = 0, 1, 2, 3, 4, 5, 6
F_STATIC, F_MOVING, F_MEDGE, F_EMATCH, F_HIST = 7, 8, 9, 10, 11


@njit(cache=True)
def _find(parent, a):
    root = a
    while parent[root] != root:
        root = parent[root]
    while parent[a] != root:          # path compression
        nxt = parent[a]
        parent[a] = root
        a = nxt
    return root


@njit(cache=True)
def _union(parent, feat, a, b):
    ra = _find(parent, a)
    rb = _find(parent, b)
    if ra == rb:
        return ra
    if rb < ra:
        ra, rb = rb, ra
    parent[rb] = ra                   # keep the smaller label as root
    feat[ra, F_MINX] = min(feat[ra, F_MINX], feat[rb, F_MINX])
    feat[ra, F_MAXX] = max(feat[ra, F_MAXX], feat[rb, F_MAXX])
    feat[ra, F_MINY] = min(feat[ra, F_MINY], feat[rb, F_MINY])
    feat[ra, F_MAXY] = max(feat[ra, F_MAXY], feat[rb, F_MAXY])
    for k in range(F_AREA, N_FEAT):
        feat[ra, k] += feat[rb, k]
    return ra


@njit(cache=True)
def single_pass_ccl(mask, static, moving, medge, ematch, gray):
    """All inputs HxW; mask/static/moving/medge/ematch are uint8 0/1, gray uint8.

    Returns an (n_blobs, N_FEAT) int64 array, blobs ordered by first pixel.
    """
    h, w = mask.shape
    max_labels = (h * w) // 2 + 2
    parent = np.empty(max_labels, np.int32)
    feat = np.zeros((max_labels, N_FEAT), np.int64)
    prev = np.zeros(w, np.int32)      # labels of the previous row (0 = background)
    cur = np.zeros(w, np.int32)
    next_label = 1

    for y in range(h):
        for x in range(w):
            if mask[y, x] == 0:
                cur[x] = 0
                continue
            lab = 0
            # 8-connected neighbours already visited: left, up-left, up, up-right
            if x > 0 and cur[x - 1] != 0:
                lab = cur[x - 1]
            if x > 0 and prev[x - 1] != 0:
                lab = prev[x - 1] if lab == 0 else _union(parent, feat, lab, prev[x - 1])
            if prev[x] != 0:
                lab = prev[x] if lab == 0 else _union(parent, feat, lab, prev[x])
            if x + 1 < w and prev[x + 1] != 0:
                lab = prev[x + 1] if lab == 0 else _union(parent, feat, lab, prev[x + 1])
            if lab == 0:
                lab = next_label
                next_label += 1
                parent[lab] = lab
                feat[lab, F_MINX] = x
                feat[lab, F_MAXX] = x
                feat[lab, F_MINY] = y
                feat[lab, F_MAXY] = y
            else:
                lab = _find(parent, lab)
            cur[x] = lab
            # accumulate this pixel's features into its root
            if x < feat[lab, F_MINX]:
                feat[lab, F_MINX] = x
            if x > feat[lab, F_MAXX]:
                feat[lab, F_MAXX] = x
            if y > feat[lab, F_MAXY]:
                feat[lab, F_MAXY] = y
            feat[lab, F_AREA] += 1
            feat[lab, F_SX] += x
            feat[lab, F_SY] += y
            feat[lab, F_STATIC] += static[y, x]
            feat[lab, F_MOVING] += moving[y, x]
            feat[lab, F_MEDGE] += medge[y, x]
            feat[lab, F_EMATCH] += ematch[y, x]
            feat[lab, F_HIST + (gray[y, x] >> 5)] += 1
        for x in range(w):            # current row becomes previous row
            prev[x] = cur[x]

    n = 0
    for lab in range(1, next_label):
        if parent[lab] == lab:
            n += 1
    out = np.empty((n, N_FEAT), np.int64)
    i = 0
    for lab in range(1, next_label):
        if parent[lab] == lab:
            out[i, :] = feat[lab, :]
            i += 1
    return out
