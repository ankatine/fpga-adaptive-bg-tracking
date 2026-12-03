"""Stages 11-12. Kalman + Hungarian tracker with evidence-based release.

Runs on the PS, so floating point is fine here.

Track states:
    TENTATIVE   new, not yet confirmed (needs confirm_hits consecutive matches)
    MOVING      confirmed and moving
    STATIONARY  confirmed, speed < stationary_speed for stationary_frames frames
    COASTING    confirmed, missed in the latest frame(s)
    RELEASED    handed back to the background (dynamic background, ghost or permanent change);
                kept for absorb_frames to send an ABSORB box, then removed
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from blobs import Box, POLICY_PROTECT, POLICY_ABSORB

TENTATIVE, MOVING, STATIONARY, COASTING, RELEASED = (
    "tentative", "moving", "stationary", "coasting", "released")
BIG = 1e6


class Track:
    def __init__(self, tid, blob, p):
        self.id = tid
        self.x = np.array([blob.cx, blob.cy, blob.w, blob.h, 0.0, 0.0])
        self.P = np.diag([p["kf_r_pos"], p["kf_r_pos"], p["kf_r_size"], p["kf_r_size"],
                          p["kf_p0_vel"], p["kf_p0_vel"]]).astype(float)
        self.hits = 1
        self.misses = 0
        self.state = TENTATIVE
        self.still_frames = 0
        self.stationary_frames = 0
        self.hist = blob.hist.copy()
        self.eco_ema = blob.eco
        self.stab_ema = blob.stability
        self.last_blob = blob
        self.release_reason = ""
        self.released_left = 0

    def box(self, x=None):
        cx, cy, w, h = (self.x if x is None else x)[:4]
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


class Tracker:
    def __init__(self, params: dict):
        self.p = params
        p = params
        self.F = np.eye(6)
        self.F[0, 4] = self.F[1, 5] = 1.0
        self.H = np.zeros((4, 6))
        self.H[:4, :4] = np.eye(4)
        self.Q = np.diag([p["kf_q_pos"], p["kf_q_pos"], p["kf_q_size"], p["kf_q_size"],
                          p["kf_q_vel"], p["kf_q_vel"]])
        self.R = np.diag([p["kf_r_pos"], p["kf_r_pos"], p["kf_r_size"], p["kf_r_size"]])
        self.tracks = []
        self.next_id = 1
        self.frame = 0
        self.hold_release = False

    # ------------------------------------------------------------ main step
    def update(self, blobs, hold_release=False):
        """hold_release: skip release decisions this frame (e.g. right after a lighting change)."""
        p = self.p
        self.hold_release = hold_release
        live = [t for t in self.tracks if t.state != RELEASED]

        for t in live:                                   # Kalman predict
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q

        matches, un_t, un_b = self._associate(live, blobs)

        for ti, bi in matches:                           # Kalman update + bookkeeping
            t, b = live[ti], blobs[bi]
            z = np.array([b.cx, b.cy, b.w, b.h])
            S = self.H @ t.P @ self.H.T + self.R
            K = t.P @ self.H.T @ np.linalg.inv(S)
            t.x = t.x + K @ (z - self.H @ t.x)
            t.P = (np.eye(6) - K @ self.H) @ t.P
            t.hits += 1
            t.misses = 0
            t.hist = 0.8 * t.hist + 0.2 * b.hist
            t.eco_ema += (b.eco - t.eco_ema) / (1 << p["eco_ema_shift"])
            t.stab_ema += (b.stability - t.stab_ema) / (1 << p.get("stab_ema_shift", 3))
            t.last_blob = b

        for ti in un_t:
            t = live[ti]
            t.misses += 1
            t.x[4:6] *= 0.5                              # do not extrapolate a lost object far

        released = [t.last_blob for t in self.tracks if t.state == RELEASED]
        for bi in un_b:                                  # new tentative tracks
            b = blobs[bi]
            bb = (b.x, b.y, b.x + b.w, b.y + b.h)
            if any(_iou(bb, (r.x, r.y, r.x + r.w, r.y + r.h)) > 0.3 for r in released):
                continue                                 # region is being absorbed: no new track
            self.tracks.append(Track(self.next_id, b, p))
            self.next_id += 1

        matched_ids = {live[ti].id for ti, _ in matches}
        live_ids = {t.id for t in live}
        for t in list(self.tracks):
            if t.id not in live_ids and t.state == TENTATIVE:
                continue                                 # born this frame: nothing to judge yet
            self._update_state(t, t.id in matched_ids)

        self.frame += 1
        return self.tracks

    # ------------------------------------------------------------ association
    def _associate(self, tracks, blobs):
        p = self.p
        if not tracks or not blobs:
            return [], list(range(len(tracks))), list(range(len(blobs)))
        cost = np.full((len(tracks), len(blobs)), BIG)
        for i, t in enumerate(tracks):
            tb = t.box()
            S = (self.H @ t.P @ self.H.T + self.R)[:2, :2]
            S_inv = np.linalg.inv(S)
            for j, b in enumerate(blobs):
                bb = (b.x, b.y, b.x + b.w, b.y + b.h)
                iou = _iou(tb, bb)
                r = np.array([b.cx - t.x[0], b.cy - t.x[1]])
                dist = float(np.hypot(*r))
                ok = iou > p["iou_gate"] or dist < p["dist_gate"]
                if ok and p["use_mahalanobis"]:
                    ok = float(r @ S_inv @ r) < p["chi2_gate"] or iou > p["iou_gate"]
                if not ok:
                    continue
                bhat = np.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(t.hist * b.hist)))))
                cost[i, j] = (1.0 - iou) + p["hist_weight"] * bhat
        rows, cols = linear_sum_assignment(cost)
        matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < BIG]
        mt = {r for r, _ in matches}
        mb = {c for _, c in matches}
        return (matches, [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(blobs)) if j not in mb])

    # ------------------------------------------------------------ state machine
    def _update_state(self, t, matched):
        p = self.p
        if t.state == RELEASED:
            t.released_left -= 1
            if t.released_left <= 0:
                self.tracks.remove(t)
            return

        if t.state == TENTATIVE:
            if not matched:
                self.tracks.remove(t)                    # one miss before confirmation: drop
                return
            if t.hits >= p["confirm_hits"]:
                t.state = MOVING
            else:
                return

        if not matched:
            if t.misses > p["max_age"]:
                self.tracks.remove(t)
            else:
                t.state = COASTING
            return

        speed = float(np.hypot(t.x[4], t.x[5]))
        t.still_frames = t.still_frames + 1 if speed < p["stationary_speed"] else 0
        if t.still_frames >= p["stationary_frames"]:
            t.state = STATIONARY
            t.stationary_frames += 1
        else:
            t.state = MOVING
            t.stationary_frames = 0

        if t.state == STATIONARY and not self.hold_release:   # evidence-based release rule
            b = t.last_blob
            # dynamic test only after a grace period: a real object that has just stopped
            # still shows fast-model foreground until the fast background absorbs it (~1-2 s)
            if (t.stationary_frames >= p.get("dynamic_min_frames", 60)
                    and t.stab_ema > p.get("stab_dynamic", 0.5)):
                self._release(t, "dynamic")              # keeps changing in place: water, leaves, flicker
            elif b.static_ratio >= p["static_ratio_min"] and t.eco_ema < p["eco_ghost"]:
                self._release(t, "ghost")
            elif t.stationary_frames >= p["t_hold_max_s"] * p["fps"]:
                self._release(t, "timeout")

    def _release(self, t, reason):
        t.state = RELEASED
        t.release_reason = reason
        t.released_left = self.p["absorb_frames"]

    # ------------------------------------------------------------ feedback to the PL
    def protected_boxes(self, width, height):
        """Boxes for the next frame, ABSORB first, then stationary, then moving."""
        p = self.p
        m = p["box_margin"]
        cands = []
        for t in self.tracks:
            if t.state == RELEASED:
                b = t.last_blob
                box = (b.x, b.y, b.x + b.w, b.y + b.h)
                cands.append((0, -b.area, box, POLICY_ABSORB))
            elif t.state in (MOVING, STATIONARY) or (t.state == COASTING and t.misses <= p["coast_protect"]):
                box = t.box(self.F @ t.x)                # predicted position in the next frame
                prio = 1 if t.state == STATIONARY else 2
                cands.append((prio, -t.x[2] * t.x[3], box, POLICY_PROTECT))
        cands.sort(key=lambda c: (c[0], c[1]))
        out = []
        for _, _, (x0, y0, x1, y1), pol in cands[: p["max_boxes"]]:
            out.append(Box(x0=int(max(0, np.floor(x0) - m)), y0=int(max(0, np.floor(y0) - m)),
                           x1=int(min(width - 1, np.ceil(x1) + m)),
                           y1=int(min(height - 1, np.ceil(y1) + m)), policy=pol))
        return out

    def report(self):
        """Confirmed tracks for logging: (id, x, y, w, h, state, release_reason)."""
        rows = []
        for t in self.tracks:
            if t.state == TENTATIVE:
                continue
            if t.state == RELEASED:
                b = t.last_blob
                rows.append((t.id, b.x, b.y, b.w, b.h, t.state, t.release_reason))
            else:
                x0, y0, x1, y1 = t.box()
                rows.append((t.id, x0, y0, x1 - x0, y1 - y0, t.state, ""))
        return rows


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
