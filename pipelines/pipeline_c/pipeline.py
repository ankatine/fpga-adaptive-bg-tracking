"""Pipeline C (maximal on-chip memory): pixel stages 1-10.

Per-pixel state (what the hardware keeps in BRAM, 5 bytes per pixel):
    B_L  slow background, 16 bit, 8.8 fixed point
    B_S  fast background, 12 bit, 8.4 fixed point (stored in uint16)
    C    static counter, 4 bit (0..15)        (packed with B_S in hardware)
    D    mean absolute deviation, 8 bit
"""
import time
import numpy as np

from stages import to_gray, blur3, open_close, sobel_edges, dilate3, mask_boundary
from ccl import (single_pass_ccl, F_MINX, F_MAXX, F_MINY, F_MAXY, F_AREA, F_SX, F_SY,
                 F_STATIC, F_MOVING, F_MEDGE, F_EMATCH, F_HIST)
from blobs import Blob, Box, POLICY_PROTECT, POLICY_ABSORB


class PipelineC:
    def __init__(self, params: dict):
        self.p = params
        h, w = params["height"], params["width"]
        self.shape = (h, w)
        self.B_L = np.zeros((h, w), np.uint16)
        self.B_S = np.zeros((h, w), np.uint16)
        self.C = np.zeros((h, w), np.uint8)
        self.D = np.zeros((h, w), np.uint8)
        self.gain_q8 = 256                 # global gain g in Q8.8 (256 = 1.0)
        self.frame = 0
        self.relearn_left = 0
        self.hold_left = 0                 # frames during which the tracker must not release tracks
        self.boxes = []                    # boxes for the NEXT frame, from the tracker
        self.timing = {}
        self.debug = {}

    # ------------------------------------------------------------------ API
    @property
    def hold_release(self) -> bool:
        """True right after a lighting change: release decisions would be unreliable."""
        return self.hold_left > 0

    def set_protected_boxes(self, boxes):
        """Called by the tracker after each frame; used for the next frame."""
        self.boxes = list(boxes)[: self.p["max_boxes"]]

    def process(self, frame_rgb: np.ndarray):
        """frame_rgb: HxWx3 uint8 RGB at the pipeline resolution.

        Returns (mask uint8 0/255, list[Blob]).
        """
        p = self.p
        tm = {}
        t = time.perf_counter()

        # Stages 1-2: grayscale + 3x3 Gaussian
        I = blur3(to_gray(frame_rgb)).astype(np.int32)
        tm["gray_blur"] = _lap(t); t = time.perf_counter()

        if self.frame == 0:                # start from the first frame
            self.B_L[:] = (I << 8).astype(np.uint16)
            self.B_S[:] = (I << 4).astype(np.uint16)

        # Integer parts of both backgrounds, with global gain compensation
        bl = self.B_L.astype(np.int32) >> 8
        bs = self.B_S.astype(np.int32) >> 4
        # The gain is measured against the slow model and applied only to it: the fast
        # model re-learns a brightness change by itself within ~0.5 s, so applying g to it
        # would compensate twice.
        if p["gain_compensation"]:
            blg = np.clip((self.gain_q8 * bl) >> 8, 0, 255)
        else:
            blg = bl
        bsg = bs

        # Stage 6: per-pixel adaptive threshold
        diff_l = np.abs(I - blg)
        diff_s = np.abs(I - bsg)
        D = self.D.astype(np.int32)
        T = np.maximum(p["t_min"], p["d_gain"] * D)
        F_L = diff_l > T                   # slow-model foreground: moving + stopped objects (+ ghosts)
        F_S = diff_s > T                   # fast-model foreground: recently changing pixels
        tm["threshold"] = _lap(t); t = time.perf_counter()

        # Stage 7: illumination-change detector
        n_pix = I.size
        if self.frame >= p["startup_frames"] and np.count_nonzero(F_L) > p["illum_limit"] * n_pix:
            self.relearn_left = p["illum_frames"]
            self.hold_left = 2 * p["illum_frames"]     # relearning + time for the fast model to settle
        elif self.hold_left > 0:
            self.hold_left -= 1

        # Stages 3 + 5: background update with selective update
        if self.frame < p["startup_frames"]:
            k_l = k_s = p["k_init"]
        elif self.relearn_left > 0:
            k_l = k_s = p["illum_k"]
            self.relearn_left -= 1
        else:
            k_l, k_s = p["k_slow"], p["k_fast"]

        k_map = np.full(self.shape, k_l, np.int32)
        freeze = np.zeros(self.shape, bool)
        in_boxes = np.zeros(self.shape, bool)       # pixels covered by tracker boxes
        if self.frame >= p["startup_frames"]:
            # PROTECT boxes first, ABSORB boxes last so that absorbing always wins
            for b in sorted(self.boxes, key=lambda bx: bx.policy == POLICY_ABSORB):
                ys, xs = slice(max(b.y0, 0), b.y1 + 1), slice(max(b.x0, 0), b.x1 + 1)
                in_boxes[ys, xs] = True
                if b.policy == POLICY_PROTECT:
                    region_fg = F_L[ys, xs]
                    if p["k_protect"] == 0:
                        freeze[ys, xs] |= region_fg
                    else:
                        k_map[ys, xs][region_fg] = p["k_protect"]
                elif b.policy == POLICY_ABSORB:
                    k_map[ys, xs] = p["k_absorb"]
                    freeze[ys, xs] = False

        BL = self.B_L.astype(np.int32)
        d_l = (I << 8) - BL
        BL = np.where(freeze, BL, BL + (d_l >> k_map))       # arithmetic shift, as in hardware
        self.B_L = np.clip(BL, 0, 65535).astype(np.uint16)

        BS = self.B_S.astype(np.int32)
        BS = BS + (((I << 4) - BS) >> k_s)                   # fast model always learns
        self.B_S = np.clip(BS, 0, 4095).astype(np.uint16)

        # Deviation D, updated on every pixel outside tracked objects. Updating only on
        # background pixels deadlocks: a pixel that is always foreground (water, leaves)
        # would never raise its own threshold.
        # Foreground pixels learn more slowly (d_shift_fg): a car crossing a pixel for a
        # second barely changes D, while spray or leaves changing for seconds still raise it.
        # d_shift_fg = d_shift gives the same rate everywhere.
        shift = np.where(F_L, p.get("d_shift_fg", p["d_shift"]), p["d_shift"])
        D_new = D + ((diff_l - D) >> shift)
        self.D = np.where(in_boxes, D, np.clip(D_new, 0, 255)).astype(np.uint8)

        # Stage 4: static counter, every counter_every-th frame
        if self.frame % p["counter_every"] == 0:
            C = self.C.astype(np.int32)
            C = np.where(F_L & ~F_S, np.minimum(C + 1, 15), C)
            C = np.where(F_S, 0, C)
            C = np.where(~F_L, np.maximum(C - 1, 0), C)
            self.C = C.astype(np.uint8)

        # Gain for the next frame: g = sum(I) / sum(B) over pixels outside tracked objects (Q8.8).
        # Not "background pixels only": after a global light change every pixel is foreground.
        if p["gain_compensation"]:
            bg = ~in_boxes
            s_b = int(bl[bg].sum())
            if s_b > 0:
                g = int(min(max((int(I[bg].sum()) << 8) // s_b, 128), 512))
                if abs(g - self.gain_q8) > p.get("gain_jump_q8", 8):   # sudden light change
                    self.hold_left = max(self.hold_left, 2 * p["illum_frames"])
                self.gain_q8 = g
        tm["background"] = _lap(t); t = time.perf_counter()

        # Stage 8: morphology
        mask = open_close(F_L)
        tm["morphology"] = _lap(t); t = time.perf_counter()

        # Stage 10 inputs: image edges, mask edges and their matches
        edges = sobel_edges(I.astype(np.uint8), p["t_edge"])
        if p["edge_tolerance"]:
            edges = dilate3(edges)          # accept a 1-pixel offset
        medge = mask_boundary(mask)
        ematch = medge & edges
        static = self.C >= p["counter_static"]
        tm["edges"] = _lap(t); t = time.perf_counter()

        # Stage 9: single-pass connected components with per-blob features
        feat = single_pass_ccl(mask.view(np.uint8), static.view(np.uint8), F_S.view(np.uint8),
                               medge.view(np.uint8), ematch.view(np.uint8), I.astype(np.uint8))
        blobs = []
        relearning = self.relearn_left > 0
        for f in feat:
            area = int(f[F_AREA])
            if area < p["a_min"]:
                continue
            if relearning and area > 0.25 * n_pix:
                continue                    # lighting change, not an object

            medges = int(f[F_MEDGE])
            hist = f[F_HIST:F_HIST + 8].astype(np.float64)
            blobs.append(Blob(
                x=int(f[F_MINX]), y=int(f[F_MINY]),
                w=int(f[F_MAXX] - f[F_MINX] + 1), h=int(f[F_MAXY] - f[F_MINY] + 1),
                area=area, cx=f[F_SX] / area, cy=f[F_SY] / area,
                static_ratio=f[F_STATIC] / area,
                stability=f[F_MOVING] / area,
                eco=(f[F_EMATCH] / medges) if medges > 0 else 0.0,
                hist=hist / hist.sum()))
        tm["ccl"] = _lap(t)

        self.debug = {"bg_slow": bl.astype(np.uint8), "bg_fast": bs.astype(np.uint8),
                      "fg_fast": F_S, "counter": self.C, "edges": edges}
        self.timing = tm
        self.frame += 1
        return (mask.astype(np.uint8) * 255), blobs


def _lap(t0):
    return (time.perf_counter() - t0) * 1000.0
