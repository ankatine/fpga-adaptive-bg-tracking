"""Pixel stages of Pipeline C, written as bit-exact integer operations.

Every function uses integer NumPy arrays and shifts only, so the results are
exactly what the planned HLS hardware will produce. No floating point here.
"""
import numpy as np


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Stage 1. Y = (77R + 150G + 29B) >> 8.  rgb: HxWx3 uint8 (RGB order)."""
    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)
    return ((77 * r + 150 * g + 29 * b) >> 8).astype(np.uint8)


def _shifted(img: np.ndarray, pad_mode: str, value=0):
    """Return a function giving the 3x3 neighbour at offset (dy, dx)."""
    if pad_mode == "edge":
        p = np.pad(img, 1, mode="edge")
    else:
        p = np.pad(img, 1, mode="constant", constant_values=value)
    h, w = img.shape

    def at(dy, dx):
        return p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return at


def blur3(gray: np.ndarray) -> np.ndarray:
    """Stage 2. 3x3 Gaussian [1 2 1; 2 4 2; 1 2 1], sum >> 4, replicate border."""
    at = _shifted(gray.astype(np.int32), "edge")
    s = (at(-1, -1) + 2 * at(-1, 0) + at(-1, 1)
         + 2 * at(0, -1) + 4 * at(0, 0) + 2 * at(0, 1)
         + at(1, -1) + 2 * at(1, 0) + at(1, 1))
    return (s >> 4).astype(np.uint8)


def erode3(mask: np.ndarray) -> np.ndarray:
    """Binary 3x3 erosion; pixels outside the image count as 0."""
    at = _shifted(mask.astype(bool), "constant", False)
    out = np.ones_like(mask, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out &= at(dy, dx)
    return out


def dilate3(mask: np.ndarray) -> np.ndarray:
    """Binary 3x3 dilation; pixels outside the image count as 0."""
    at = _shifted(mask.astype(bool), "constant", False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= at(dy, dx)
    return out


def open_close(mask: np.ndarray) -> np.ndarray:
    """Stage 8. 3x3 opening (erode -> dilate), then 3x3 closing (dilate -> erode)."""
    opened = dilate3(erode3(mask))
    return erode3(dilate3(opened))


def sobel_edges(gray: np.ndarray, t_edge: int) -> np.ndarray:
    """Edge map for stage 10: |Gx| + |Gy| > t_edge, replicate border."""
    at = _shifted(gray.astype(np.int32), "edge")
    gx = (at(-1, 1) + 2 * at(0, 1) + at(1, 1)) - (at(-1, -1) + 2 * at(0, -1) + at(1, -1))
    gy = (at(1, -1) + 2 * at(1, 0) + at(1, 1)) - (at(-1, -1) + 2 * at(-1, 0) + at(-1, 1))
    return (np.abs(gx) + np.abs(gy)) > t_edge


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Inner boundary of the mask: mask pixels with at least one 0 neighbour."""
    return mask & ~erode3(mask)
