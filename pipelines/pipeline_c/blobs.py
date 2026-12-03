"""Data types passed between the pixel pipeline and the tracker."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Blob:
    x: int            # bounding box, top-left corner
    y: int
    w: int
    h: int
    area: int
    cx: float         # centroid
    cy: float
    static_ratio: float   # share of pixels whose static counter is high
    stability: float      # SO: share of pixels still moving (fast-model foreground)
    eco: float            # edge coefficient: mask-edge pixels matching image edges
    hist: np.ndarray = field(repr=False)   # 8-bin gray histogram, sums to 1


# Box policies sent from the tracker to the background stage
POLICY_PROTECT = 1    # slow learning (k_protect) for foreground pixels in the box
POLICY_ABSORB = 2     # fast learning (k_absorb) for all pixels in the box (ghost removal)


@dataclass
class Box:
    x0: int
    y0: int
    x1: int           # inclusive
    y1: int           # inclusive
    policy: int
