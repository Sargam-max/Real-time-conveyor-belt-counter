"""
Real-time conveyor counter: count, per-object speed, belt speed from one fixed CCTV camera.

Classical CV only (OpenCV + NumPy). No neural network is needed for the three numbers, so the
whole thing runs on a small CPU (Raspberry Pi / Jetson Nano / any NVR box) at camera frame rate.

Pipeline per frame
  1. Rectify:  warp the belt quad into a top-down strip, 1 px = MM_PER_PX mm, flow = +x.
               Every distance after this is in millimetres, so speeds are real mm/s.
  2. Belt speed: phase-correlate the two belt-edge lanes (frame t-1 vs t). The lanes are
               the strips along the belt edges that products normally don't cover.
               Sub-pixel, independent of objects, still works when the belt is empty.
  3. Foreground: background model of the belt that is only updated while the belt is moving
               (so stopped products are not absorbed), with per-column lighting gain correction
               and hysteresis thresholding (strong seeds grow into weak pixels -> dark products).
  4. Split touching objects: inside each blob, look for a column where a strong edge crosses
               (almost) the whole blob height -> the seam between two boxes.
  5. Track: predict every track forward by the *measured belt shift* (objects ride the belt),
               then greedy nearest-neighbour association. Works through slowdowns and full stops.
  6. Count: a confirmed track whose centre crosses the count line downstream is counted once.
  7. Object speed: median of per-frame displacements, using the edge that is not clipped by
               the view border (so objects entering/leaving the view don't show fake speeds).
"""
from __future__ import annotations
import math, time
from collections import deque
from dataclasses import dataclass, field
import numpy as np
import cv2

MM_PER_PX = 2.0


@dataclass
class Config:
    belt_quad_px: list            # 4 image points: TL, TR, BR, BL. TL->TR = direction of travel
    belt_width_mm: float
    belt_length_mm: float
    count_line_frac: float = 0.70
    lane_frac: float = 0.07       # belt-edge strip used for belt speed (each side)
    min_area_mm2: float = 2000.0
    min_len_mm: float = 45.0      # smallest product length (used when splitting touching blobs)
    t_strong: float = 26.0        # colour difference to the belt (grey levels)
    t_weak: float = 11.0
    bg_alpha: float = 0.05
    stop_speed: float = 6.0       # mm/s below this = belt stopped

    @classmethod
    def from_json(cls, d):
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in keys})


@dataclass
class Track:
    tid: int
    x: float; y: float            # centre, mm in belt coordinates
    box: tuple                    # x0, y0, x1, y1 mm
    hits: int = 1
    miss: int = 0
    counted: bool = False
    hist: deque = field(default_factory=lambda: deque(maxlen=15))   # (t, x0, x1, cx, clipL, clipR), ~0.6 s
    pc: deque = field(default_factory=lambda: deque(maxlen=7))      # patch-correlation speeds
    slip_frames: int = 0
    speed: float = float("nan")   # mm/s
    count_no: int = 0
    grouped: int = 0              # consecutive frames spent inside a shared blob


def _solid(mask, min_solidity=0.86):
    """Products are rigid, box-like shapes: a cut is only accepted if both pieces are solid.
    A ragged low-contrast mask is not cut on its notches."""
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False
    c = max(cnts, key=cv2.contourArea)
    ha = cv2.contourArea(cv2.convexHull(c))
    return ha > 0 and m.sum() / ha >= min_solidity


class BeltSpeed:
    """Phase correlation on the edge lanes + robust temporal smoothing."""

    def __init__(self, fps, stop_speed):
        self.fps, self.stop = fps, stop_speed
        self.prev = None
        self.hist = deque(maxlen=5)
        self.v = 0.0                         # smoothed mm/s
        self.shift_mm = 0.0                  # this frame's belt displacement (mm)
        self.conf = 0.0
        self.win = None
        self.K = 6                           # long baseline (frames) to kill sub-pixel / integer bias
        self.buf = deque(maxlen=self.K + 1)
        self.single = deque(maxlen=self.K)

    def update(self, lanes):
        f = lanes.astype(np.float32)
        f -= cv2.blur(f, (31, 1))                     # remove lighting gradients/flicker before correlating
        if self.win is None or self.win.shape != f.shape:
            self.win = cv2.createHanningWindow(f.shape[::-1], cv2.CV_32F)
        self.buf.append(f)
        if self.prev is None:
            self.prev = f; return 0.0
        (dx, dy), resp = cv2.phaseCorrelate(self.prev, f, self.win)
        self.prev = f
        self.conf = resp
        ok = resp >= 0.08 and abs(dy) <= 2
        self.single.append(dx if ok else np.nan)
        v_meas = dx * MM_PER_PX * self.fps
        # refine: correlate against the frame K steps back; accept if consistent with the summed
        # single-frame shifts (guards against aliasing on periodic belt markings)
        if len(self.buf) == self.K + 1 and np.all(np.isfinite(self.single)):
            (dxk, dyk), rk = cv2.phaseCorrelate(self.buf[0], f, self.win)
            if rk >= 0.05 and abs(dxk - float(np.sum(self.single))) < 3.0:
                v_meas = dxk / self.K * MM_PER_PX * self.fps
        if not ok:                                   # lanes occluded / featureless: trust the model
            v_meas = self.hist[-1] if self.hist else self.v
        self.hist.append(v_meas)
        v_med = float(np.median(self.hist))
        self.v = 0.6 * self.v + 0.4 * v_med if abs(v_med - self.v) < 150 else v_med
        if abs(self.v) < self.stop:
            self.v = 0.0
        # for tracking prediction use the (less smoothed) median of recent raw shifts
        self.shift_mm = (v_med if abs(v_med) >= self.stop else 0.0) / self.fps
        return self.v


class ConveyorCounter:
    def __init__(self, cfg: Config, fps: float):
        self.cfg, self.fps = cfg, fps
        self.Wr = int(round(cfg.belt_length_mm / MM_PER_PX))
        self.Hr = int(round(cfg.belt_width_mm / MM_PER_PX))
        src = np.float32(cfg.belt_quad_px)
        dst = np.float32([[0, 0], [self.Wr, 0], [self.Wr, self.Hr], [0, self.Hr]])
        self.H = cv2.getPerspectiveTransform(src, dst)
        self.Hinv = np.linalg.inv(self.H)
        lane = max(4, int(self.Hr * cfg.lane_frac))
        self.lane = lane
        self.det_y0, self.det_y1 = lane, self.Hr - lane
        self.line_x_mm = cfg.count_line_frac * cfg.belt_length_mm
        self.belt = BeltSpeed(fps, cfg.stop_speed)
        self.bg = None
        self.boot = []
        self.prev_fg = None
        self.tracks: list[Track] = []
        self.next_id = 1
        self.count = 0
        self.events = []                      # (t, count_no, track_id, speed_mm_s, belt_mm_s, slip)
        self.count_times = deque()
        self.nominal = deque(maxlen=int(fps * 60))
        self.frame_i = 0
        self.stopped_for = 0.0
        self.k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self.last_blobs = []
        self.proc_ms = deque(maxlen=50)
        self.KO = 10                                         # baseline (frames) for object speed
        self.gray_hist = deque(maxlen=self.KO + 1)
        self.shift_hist = deque(maxlen=self.KO)

    # ------------------------------------------------------------------ helpers
    def rectify(self, frame):
        return cv2.warpPerspective(frame, self.H, (self.Wr, self.Hr), flags=cv2.INTER_LINEAR)

    def to_image(self, pts_mm):
        p = np.float32(pts_mm).reshape(-1, 1, 2) / MM_PER_PX
        return cv2.perspectiveTransform(p, self.Hinv).reshape(-1, 2)

    # ------------------------------------------------------------------ foreground
    def _foreground(self, rect, gray, moving):
        y0, y1 = self.det_y0, self.det_y1
        f = rect[y0:y1].astype(np.float32)
        if self.bg is None:
            # bootstrap: temporal median of frames sampled while the belt moves (products move through)
            if moving and self.frame_i % 4 == 0:
                self.boot.append(f)
            if len(self.boot) >= 15:
                self.bg = np.median(np.stack(self.boot), axis=0).astype(np.float32)
                self.boot = []
            return None
        g = cv2.cvtColor(rect[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0
        bgg = cv2.cvtColor(self.bg.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0
        # per-column lighting gain from belt-only pixels (handles a bank of lights failing, flicker)
        ratio = g / bgg
        valid = np.ones_like(ratio, bool) if self.prev_fg is None else ~self.prev_fg
        r = np.where(valid, ratio, np.nan)
        nb = 12
        edges = np.linspace(0, r.shape[1], nb + 1).astype(int)
        gains = []
        for a, b in zip(edges, edges[1:]):
            blk = r[:, a:b]
            gains.append(np.nanmedian(blk) if np.isfinite(blk).sum() > 50 else np.nan)
        gains = np.array(gains, np.float32)
        if np.all(~np.isfinite(gains)):
            gains[:] = 1.0
        gains[~np.isfinite(gains)] = np.nanmedian(gains)
        centers = (edges[:-1] + edges[1:]) / 2
        gain_col = np.interp(np.arange(r.shape[1]), centers, gains).astype(np.float32)
        ref = self.bg * gain_col[None, :, None]
        diff = np.abs(f - ref).max(axis=2)
        # noise-adaptive thresholds
        dv = diff[valid] if valid.any() else diff.ravel()
        noise = 1.4826 * float(np.median(np.abs(dv - np.median(dv)))) if dv.size else 3.0
        ts = max(self.cfg.t_strong, 6 * noise)
        tw = max(self.cfg.t_weak, 3 * noise)
        strong = (diff > ts).astype(np.uint8)
        weak = (diff > tw).astype(np.uint8)
        # edge cue for low-contrast products (dark box on dark belt): the outline of a product is a
        # sharp edge even when its face is close to belt colour; the background has no such edges
        gcur = cv2.GaussianBlur(g, (3, 3), 0)
        gref = cv2.GaussianBlur(bgg * gain_col[None, :], (3, 3), 0)
        mag = lambda im: cv2.magnitude(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))
        edge = (mag(gcur) - mag(gref) > max(36.0, 8 * noise)).astype(np.uint8)
        weak |= cv2.dilate(edge, self.k3)
        weak = cv2.morphologyEx(weak, cv2.MORPH_OPEN, self.k3)
        n, lab = cv2.connectedComponents(weak, connectivity=8)
        keep = np.zeros(n, bool)
        keep[np.unique(lab[strong > 0])] = True
        keep[0] = False
        fg = keep[lab].astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k7)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k5)
        # fill holes
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fg = np.zeros_like(fg)
        cv2.drawContours(fg, cnts, -1, 255, -1)
        fgb = fg > 0
        # selective, motion-gated background update: never learn while the belt is stopped
        if moving:
            upd = ~cv2.dilate(fg, self.k5, iterations=2).astype(bool)
            a = self.cfg.bg_alpha
            m = upd[..., None]
            self.bg = np.where(m, (1 - a) * self.bg + a * (f / gain_col[None, :, None]), self.bg)
            # slowly follow global lighting so gains return to ~1
            self.bg = self.bg * (1 - 0.02) + 0.02 * self.bg * gain_col[None, :, None]
        self.prev_fg = fgb
        return fg, gray[y0:y1], rect[y0:y1]

    # ------------------------------------------------------------------ blobs (+ split touching)
    def _separate(self, fg, col):
        """Objects joined by a thin bridge (e.g. side-by-side boxes whose tops lean into each other in
        the oblique view): erode -> one marker per object core -> watershed back to full extent."""
        n, lab = cv2.connectedComponents(fg, connectivity=8)
        er = cv2.erode(fg, self.k9)
        nm, mk = cv2.connectedComponents(er, connectivity=8)
        min_core = self.cfg.min_area_mm2 / MM_PER_PX ** 2 / 6
        areas = np.bincount(mk.ravel(), minlength=nm)
        mk[areas[mk] < min_core] = 0
        per_comp = {}
        for m_id in np.unique(mk)[1:]:
            c = lab[mk == m_id][0]
            per_comp.setdefault(c, []).append(m_id)
        if all(len(v) < 2 for v in per_comp.values()):
            return n, lab                                       # nothing to separate (common case)
        markers = np.zeros(fg.shape, np.int32)
        markers[fg == 0] = 1
        nxt = 2
        for c in range(1, n):
            ids = per_comp.get(c, [])
            if len(ids) < 2:
                markers[lab == c] = nxt; nxt += 1
            else:
                for m_id in ids:
                    markers[mk == m_id] = nxt; nxt += 1
        ws = cv2.watershed(np.ascontiguousarray(col), markers)
        ws[(ws < 2) | (fg == 0)] = 0
        ws[ws > 0] -= 1
        return nxt - 1, ws

    def _blobs(self, fg, gray, col):
        min_area = self.cfg.min_area_mm2 / MM_PER_PX ** 2
        minlen = self.cfg.min_len_mm / MM_PER_PX
        n, lab = self._separate(fg, col)
        stats = np.zeros((n, 5), np.int64)
        for i in range(1, n):
            ys, xs = np.nonzero(lab == i)
            if len(xs):
                stats[i] = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs))
        gx = np.abs(cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, 1, 0, ksize=3))
        out = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < min_area:
                continue
            m_full = lab[y:y + h, x:x + w] == i
            # (a) neck split across the belt: two products side by side that touch at a narrow waist
            ycuts = []
            if h >= 2 * minlen:
                rw = cv2.blur(m_full.sum(1).astype(np.float32).reshape(-1, 1), (1, 5)).ravel()
                for r in range(int(minlen), h - int(minlen)):
                    lo = min(np.median(rw[:r]), np.median(rw[r:]))
                    if rw[r] < 0.65 * lo and rw[r] == rw[max(0, r - 4):r + 5].min():
                        if not ycuts or r - ycuts[-1] >= minlen:
                            ycuts.append(r)
            # (a2) deep notch cut into the blob outline (the slit between two products that touch
            #      only partly): a notch entering from the side -> cut across, from the top/bottom -> cut along
            xcuts_d = []
            cnts, _ = cv2.findContours(m_full.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                cnt = max(cnts, key=cv2.contourArea)
                hull = cv2.convexHull(cnt, returnPoints=False)
                if len(hull) > 3 and len(cnt) > 10:
                    try:
                        defects = cv2.convexityDefects(cnt, np.sort(hull, axis=0))
                    except cv2.error:
                        defects = None
                    for s_, e_, f_, d in ([] if defects is None else defects.reshape(-1, 4)):
                        depth = d / 256.0
                        (sx, sy), (ex, ey), (fx, fy) = cnt[s_][0], cnt[e_][0], cnt[f_][0]
                        if abs(ex - sx) < abs(ey - sy):            # notch from the side
                            if (depth >= max(8, 0.15 * w) and minlen <= fy <= h - minlen
                                    and all(abs(fy - c) >= minlen for c in ycuts)
                                    and _solid(m_full[:fy]) and _solid(m_full[fy:])):
                                ycuts.append(int(fy))
                        else:                                       # notch from top/bottom
                            if (depth >= max(8, 0.15 * h) and minlen <= fx <= w - minlen
                                    and _solid(m_full[:, :fx]) and _solid(m_full[:, fx:])):
                                xcuts_d.append(int(fx))
            ycuts.sort()
            yb = [0] + ycuts + [h]
            for ya, yb_ in zip(yb, yb[1:]):
                m = np.zeros_like(m_full); m[ya:yb_] = m_full[ya:yb_]
                # (b) seam split along the belt: products touching nose-to-tail
                cuts = []
                if w >= 2 * minlen and m.any():
                    e = gx[y:y + h, x:x + w] * m
                    e = cv2.dilate(e, np.ones((1, 3), np.uint8))        # tolerate slightly rotated seams
                    rows = m.sum(0).astype(np.float32) + 1e-3
                    thr = max(18.0, np.percentile(e[m], 80))
                    frac = ((e > thr) & m).sum(0) / rows                    # share of blob height with a strong x-edge
                    prof = (e * m).sum(0) / rows
                    for c in range(int(minlen), w - int(minlen)):
                        if frac[c] >= 0.65 and rows[c] > 3 and prof[c] == prof[max(0, c - 4):c + 5].max():
                            if not cuts or c - cuts[-1] >= minlen:
                                cuts.append(c)
                for c in xcuts_d:
                    if all(abs(c - k) >= minlen for k in cuts):
                        cuts.append(c)
                cuts.sort()
                bounds = [0] + cuts + [w]
                for a, b in zip(bounds, bounds[1:]):
                    ys, xs = np.nonzero(m[:, a:b])
                    if len(xs) < min_area * 0.5:
                        continue
                    x0, x1 = xs.min() + a + x, xs.max() + a + x
                    yy0, yy1 = ys.min() + y, ys.max() + y
                    cx, cy = xs.mean() + a + x, ys.mean() + y
                    out.append(dict(area=len(xs), comp=i,
                        cx=cx * MM_PER_PX, cy=(cy + self.det_y0) * MM_PER_PX,
                        box=(x0 * MM_PER_PX, (yy0 + self.det_y0) * MM_PER_PX, (x1 + 1) * MM_PER_PX, (yy1 + 1 + self.det_y0) * MM_PER_PX),
                        clipL=x0 <= 1, clipR=x1 >= self.Wr - 2))
        return self._merge_fragments(out)

    @staticmethod
    def _merge_fragments(blobs, tol=12.0, gap=18.0):
        """One product broken into stacked pieces (e.g. a stripe on the product that matches the
        belt colour): pieces with the same front and back edge, one directly above the other, are
        one object. Two different products almost never share both edges to within 12 mm."""
        merged = True
        while merged:
            merged = False
            for i in range(len(blobs)):
                for j in range(i + 1, len(blobs)):
                    a, b = blobs[i]["box"], blobs[j]["box"]
                    vgap = max(a[1], b[1]) - min(a[3], b[3])
                    if (blobs[i]["comp"] != blobs[j]["comp"] and abs(a[0] - b[0]) <= tol
                            and abs(a[2] - b[2]) <= tol and vgap <= gap):
                        A, B = blobs[i], blobs[j]
                        w = A["area"] + B["area"]
                        blobs[i] = dict(area=w, comp=A["comp"], cx=(A["cx"] * A["area"] + B["cx"] * B["area"]) / w,
                                        cy=(A["cy"] * A["area"] + B["cy"] * B["area"]) / w,
                                        box=(min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])),
                                        clipL=A["clipL"] or B["clipL"], clipR=A["clipR"] or B["clipR"])
                        del blobs[j]; merged = True; break
                if merged:
                    break
        return blobs

    # ------------------------------------------------------------------ tracking + counting
    def _track(self, blobs, t, v_belt):
        shift = self.belt.shift_mm
        for tr in self.tracks:                                  # predict: objects ride the belt
            tr.x += shift
            tr.box = (tr.box[0] + shift, tr.box[1], tr.box[2] + shift, tr.box[3])
        ut, ub = set(), set()
        # merge handling: one blob covering >=2 confirmed tracks (touching objects the splitter
        # could not separate this frame) -> those tracks coast on the belt prediction, no update
        for bi, b in enumerate(blobs):
            x0, y0, x1, y1 = b["box"]
            inside = [ti for ti, tr in enumerate(self.tracks) if tr.hits >= 4 and ti not in ut
                      and x0 - 10 <= tr.x <= x1 + 10 and y0 - 10 <= tr.y <= y1 + 10]
            if len(inside) >= 2:
                group = [self.tracks[ti] for ti in inside]
                for tr in group:
                    tr.grouped += 1
                if max(tr.grouped for tr in group) <= 8:
                    ub.add(bi)
                    for ti in inside:
                        tr = self.tracks[ti]
                        ut.add(ti); tr.hits += 1; tr.miss = 0
                        self._check_cross(tr, tr.x - shift, t, v_belt)
                else:
                    # never seen apart for a while: these were pieces of ONE product. Keep the oldest
                    # track, drop the others (without losing a count already made)
                    keep = min(group, key=lambda tr: tr.tid)
                    keep.counted = any(tr.counted for tr in group)
                    keep.count_no = max(tr.count_no for tr in group)
                    for tr in group:
                        if tr is not keep:
                            tr.miss = 999
                            ut.add(self.tracks.index(tr))
        pairs = []
        for ti, tr in enumerate(self.tracks):
            if ti in ut:
                continue
            for bi, b in enumerate(blobs):
                if bi in ub:
                    continue
                dx, dy = b["cx"] - tr.x, b["cy"] - tr.y
                gate = 35 + 0.5 * abs(shift)
                if abs(dx) < gate + 0.5 * (tr.box[2] - tr.box[0]) * 0.5 and abs(dy) < 45:
                    pairs.append((abs(dx) + 0.6 * abs(dy), ti, bi))
        pairs.sort()
        for c, ti, bi in pairs:
            if ti in ut or bi in ub:
                continue
            ut.add(ti); ub.add(bi)
            tr, b = self.tracks[ti], blobs[bi]
            px = tr.x - shift                            # last measured centre
            # blob changed size abruptly (a split/merge happened): positions before and after are
            # not comparable, so restart the speed window instead of reporting a fake speed
            Lold, Lnew = tr.box[2] - tr.box[0], b["box"][2] - b["box"][0]
            Wold, Wnew = tr.box[3] - tr.box[1], b["box"][3] - b["box"][1]
            if (not (b["clipL"] or b["clipR"]) and tr.hist and not (tr.hist[-1][4] or tr.hist[-1][5])
                    and (abs(Lnew - Lold) > 0.2 * max(Lold, 1) + 6 or abs(Wnew - Wold) > 0.25 * max(Wold, 1) + 6)):
                tr.hist.clear()
            tr.x, tr.y, tr.box = b["cx"], b["cy"], b["box"]
            tr.hist.append((t, b["box"][0], b["box"][2], b["cx"], b["clipL"], b["clipR"]))
            tr.hits += 1; tr.miss = 0; tr.grouped = 0
            sp = self._patch_speed(tr)
            if sp is not None:
                tr.pc.append(sp)
            reg = self._speed(tr)
            if len(tr.pc) >= 3:
                pcs = float(np.median(tr.pc))
                # the outline-based estimate is the more precise one when the mask is clean; the
                # texture-based one is the robust one. Trust the outline only when both agree.
                tr.speed = reg if (reg is not None and abs(reg - pcs) <= 0.04 * abs(pcs) + 3) else pcs
            elif reg is not None:
                tr.speed = reg
            self._check_cross(tr, px, t, v_belt)
        born = []
        for bi, b in enumerate(blobs):
            if bi not in ub:
                tr = Track(self.next_id, b["cx"], b["cy"], b["box"])
                tr.hist.append((t, b["box"][0], b["box"][2], b["cx"], b["clipL"], b["clipR"]))
                tr.counted = b["cx"] >= self.line_x_mm          # born past the line: never count
                self.next_id += 1
                born.append(tr)
        alive = []
        for ti, tr in enumerate(self.tracks):
            if ti not in ut:
                tr.miss += 1                                    # keep coasting on the belt prior
            if tr.miss > 12 or tr.box[0] > self.cfg.belt_length_mm + 10:
                continue
            if tr.hits < 3 and tr.miss > 2:
                continue
            alive.append(tr)
        alive += born
        # two tracks sitting on the same object (left over from a bad split) -> keep the older one
        alive.sort(key=lambda tr: tr.tid)
        keep = []
        for tr in alive:
            dup = False
            for k in keep:
                ox = min(tr.box[2], k.box[2]) - max(tr.box[0], k.box[0])
                oy = min(tr.box[3], k.box[3]) - max(tr.box[1], k.box[1])
                if ox > 0 and oy > 0:
                    inter = ox * oy
                    small = min((tr.box[2] - tr.box[0]) * (tr.box[3] - tr.box[1]), (k.box[2] - k.box[0]) * (k.box[3] - k.box[1]))
                    if inter > 0.6 * small:
                        dup = True
                # pieces of one rigid product: same front and back edge, stacked across the belt
                if (tr.hits >= 3 and k.hits >= 3 and abs(tr.box[0] - k.box[0]) < 12 and abs(tr.box[2] - k.box[2]) < 12
                        and -oy < 24):
                    dup = True
                if dup:
                    k.counted = k.counted or tr.counted
                    k.count_no = max(k.count_no, tr.count_no)
                    k.box = (min(k.box[0], tr.box[0]), min(k.box[1], tr.box[1]), max(k.box[2], tr.box[2]), max(k.box[3], tr.box[3]))
                    break
            if not dup:
                keep.append(tr)
        alive = keep
        self.tracks = alive
        for tr in self.tracks:
            tr.slip_frames = tr.slip_frames + 1 if self._slipping(tr, v_belt) else 0

    def _check_cross(self, tr, px, t, v_belt):
        if px < self.line_x_mm <= tr.x and not tr.counted and tr.hits >= 4:
            tr.counted = True
            self.count += 1; tr.count_no = self.count
            self.count_times.append(t)
            spd = tr.speed if math.isfinite(tr.speed) else v_belt
            self.events.append((round(t, 2), self.count, tr.tid, round(spd, 1), round(v_belt, 1),
                                self._slipping(tr, v_belt)))

    def _patch_speed(self, tr):
        """Measure how far the product's own surface moved over KO frames by phase-correlating its
        image patch now against the same patch KO frames ago (displaced by the belt travel).
        This uses the product's texture/print/edges, so it does not care whether the mask was
        clean, fragmented or merged; and a slipping product shows up as a residual shift."""
        if len(self.gray_hist) < self.KO + 1 or tr.hits < self.KO:
            return None
        x0, y0, x1, y1 = tr.box
        if x0 < 4 or x1 > self.cfg.belt_length_mm - 4:
            return None
        pad = 0.12
        bx0, bx1 = x0 + pad * (x1 - x0), x1 - pad * (x1 - x0)
        by0, by1 = y0 + pad * (y1 - y0), y1 - pad * (y1 - y0)
        c0, c1 = int(bx0 / MM_PER_PX), int(bx1 / MM_PER_PX)
        r0, r1 = int(by0 / MM_PER_PX), int(by1 / MM_PER_PX)
        if c1 - c0 < 16 or r1 - r0 < 12:
            return None
        pred = float(np.sum(self.shift_hist)) / MM_PER_PX          # belt travel over KO frames (px)
        o0 = int(round(c0 - pred))
        if o0 < 0:
            return None
        cur = self.gray_hist[-1][r0:r1, c0:c1]
        old = self.gray_hist[0][r0:r1, o0:o0 + (c1 - c0)]
        if old.shape != cur.shape:
            return None
        win = cv2.createHanningWindow(cur.shape[::-1], cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(old - old.mean(), cur - cur.mean(), win)
        if resp < 0.15 or abs(dx) > 0.4 * (c1 - c0) or abs(dy) > 4:
            return None
        return (pred - (o0 - (c0 - pred)) + dx) * MM_PER_PX * self.fps / self.KO

    @staticmethod
    def _speed(tr):
        """Least-squares slope of position vs time over ~0.6 s, per feature, using only the
        features that are not clipped by the view border; median across features."""
        if len(tr.hist) < 5:
            return None
        h = np.array(tr.hist, dtype=np.float64)
        t = h[:, 0]
        feats = [(h[:, 1], h[:, 4] == 0), (h[:, 2], h[:, 5] == 0), (h[:, 3], (h[:, 4] == 0) & (h[:, 5] == 0))]
        slopes = []
        for x, ok in feats:
            if ok.sum() >= 5 and np.ptp(t[ok]) >= 0.15:
                slopes.append(np.polyfit(t[ok], x[ok], 1)[0])
        return float(np.median(slopes)) if slopes else None

    @staticmethod
    def _slipping(tr, v_belt):
        return (abs(v_belt) > 30 and math.isfinite(tr.speed) and len(tr.hist) >= 12
                and abs(tr.speed - v_belt) > 0.18 * abs(v_belt))

    # ------------------------------------------------------------------ main entry
    def process(self, frame, t):
        t0 = time.perf_counter()
        rect = self.rectify(frame)
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        lanes = np.vstack([gray[:self.lane], gray[-self.lane:]])
        v = self.belt.update(lanes)
        moving = abs(v) >= self.cfg.stop_speed
        if moving:
            self.nominal.append(v)
            self.stopped_for = 0.0
        else:
            self.stopped_for += 1 / self.fps
        self.gray_hist.append(gray.astype(np.float32))
        self.shift_hist.append(self.belt.shift_mm)
        res = self._foreground(rect, gray, moving)
        blobs = []
        if res is not None:
            fg, g, col = res
            blobs = self._blobs(fg, g, col)
            self._track(blobs, t, v)
        self.last_blobs = blobs
        while self.count_times and t - self.count_times[0] > 60:
            self.count_times.popleft()
        self.frame_i += 1
        self.proc_ms.append((time.perf_counter() - t0) * 1000)
        self.last_rect = rect
        return self.state(t)

    def state(self, t):
        v = self.belt.v
        nominal = float(np.median(self.nominal)) if len(self.nominal) > 25 else v
        if self.bg is None:
            status = "LEARNING BELT"
        elif self.stopped_for > 0.5:
            status = "BELT STOPPED"
        elif nominal > 0 and v < 0.6 * nominal:
            status = "SLOW"
        else:
            status = "RUNNING"
        return dict(t=round(t, 2), count=self.count, belt_mm_s=round(v, 1), belt_m_min=round(v * 0.06, 2),
                    status=status, per_min=len(self.count_times) if t >= 60 else round(len(self.count_times) * 60 / max(t, 1), 1),
                    objects=[dict(id=tr.tid, speed_mm_s=None if not math.isfinite(tr.speed) else round(tr.speed, 1),
                                  slip=tr.slip_frames > 6) for tr in self.tracks if tr.hits >= 4 and tr.miss == 0],
                    proc_ms=round(float(np.mean(self.proc_ms)), 2) if self.proc_ms else 0.0)
