"""
Synthetic CCTV-style conveyor footage + ground truth.

Why synthetic: lets every hard case happen on cue and gives exact ground truth
(true count, true belt speed, true object speed) to measure the counter against.
The counter itself never reads anything from this file except the video and the
calibration JSON a human would produce by clicking 4 belt corners.

Scene is drawn top-down in millimetres, then warped through a homography into an
off-angle 960x540 camera view, with noise, blur, vignette, OSD timestamp, and
low-bitrate H.264 so it looks/behaves like a real CCTV stream.

Hard cases scripted on the timeline (seconds):
  0-12   normal running, uneven spacing, side-by-side pair
  8-11   three boxes touching nose-to-tail
  12-18  belt slows down
  24-31  belt ramps to a full stop, stands still ~5 s, restarts
  34-48  fast running, more touching objects, a can that rolls/slips (moves slower than belt)
  38-45  one bank of lights fails -> left half of frame goes dim
  50-52  lighting flicker
"""
import json, math, os, subprocess, sys
import numpy as np
import cv2

FPS = 25
DUR = 60.0
W, H = 960, 540
BELT_W = 400.0          # mm
VIS_L = 1200.0          # visible belt length used for calibration (mm)
SX0, SY0 = 300, 600     # scene offset: scene_px = mm + offset (1 px = 1 mm)
SCW, SCH = 1800, 1250
LINE_X = 0.70 * VIS_L   # ground-truth count line (same fraction the counter uses)

rng = np.random.default_rng(int(os.environ.get("SEED", 7)))

# ---------------------------------------------------------------- belt speed profile (mm/s)
def belt_speed(t):
    keys = [(0, 180), (12, 180), (15, 95), (24, 95), (26.5, 0), (31, 0), (33.5, 230),
            (48, 230), (50, 160), (60, 160)]
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            a = (t - t0) / (t1 - t0) if t1 > t0 else 0
            a = 0.5 - 0.5 * math.cos(math.pi * a)       # smooth ramps (motor inertia)
            return v0 + (v1 - v0) * a
    return keys[-1][1]

# ---------------------------------------------------------------- belt texture (loop)
LOOP = 3000
def make_belt():
    base = np.full((int(BELT_W), LOOP), 66, np.float32)
    base += rng.normal(0, 5, base.shape).astype(np.float32)              # rubber grain
    streak = rng.normal(0, 3, (int(BELT_W), 1)).astype(np.float32)       # longitudinal wear
    base += cv2.GaussianBlur(streak, (1, 9), 0)
    base = cv2.GaussianBlur(base, (3, 3), 0)
    for sx in (400, 1350, 2400):                                          # vulcanised splices
        base[:, sx:sx + 6] -= 10
    img = cv2.cvtColor(np.clip(base, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    # reflective tape markers on both belt edges every 150 mm (common on real lines)
    for x in range(0, LOOP, 150):
        w = 40 if (x // 150) % 4 else 70
        for y0 in (6, int(BELT_W) - 22):
            cv2.rectangle(img, (x, y0), (x + w, y0 + 16), (60, 200, 230), -1)
            cv2.rectangle(img, (x + w // 3, y0 + 4), (x + w // 3 + 6, y0 + 12), (30, 30, 30), -1)
    return img

# ---------------------------------------------------------------- static scene
def make_static():
    sc = np.zeros((SCH, SCW, 3), np.uint8)
    floor = rng.normal(118, 9, (SCH // 4, SCW // 4)).astype(np.float32)
    floor = cv2.resize(cv2.GaussianBlur(floor, (5, 5), 0), (SCW, SCH))
    floor += rng.normal(0, 4, floor.shape).astype(np.float32)
    sc[:] = np.clip(floor, 0, 255).astype(np.uint8)[..., None] * np.array([1.0, 1.0, 0.97])[None, None]
    sc[:SY0 - 260] = (sc[:SY0 - 260].astype(np.float32) * 0.55 + np.array([40, 45, 50])).astype(np.uint8)  # back wall
    cv2.rectangle(sc, (0, SY0 - 262), (SCW, SY0 - 250), (60, 60, 60), -1)
    # yellow walkway line + machine frame rails
    cv2.rectangle(sc, (0, SY0 + 470), (SCW, SY0 + 490), (40, 190, 220), -1)
    cv2.rectangle(sc, (0, SY0 - 45), (SCW, SY0 - 2), (95, 100, 105), -1)
    cv2.rectangle(sc, (0, SY0 + 402), (SCW, SY0 + 445), (85, 90, 95), -1)
    for x in range(20, SCW, 160):
        for y in (SY0 - 24, SY0 + 423):
            cv2.circle(sc, (x, y), 5, (150, 155, 160), -1, cv2.LINE_AA)
    cv2.rectangle(sc, (SX0 - 300, SY0 - 140), (SX0 - 160, SY0 - 60), (60, 90, 140), -1)   # pallet
    return sc

# ---------------------------------------------------------------- objects
PALETTE = [(70, 120, 170), (60, 110, 160), (180, 180, 175), (40, 90, 200), (160, 90, 40),
           (90, 150, 90), (200, 200, 205), (55, 60, 75), (80, 140, 190)]

def schedule():
    """Objects placed upstream in belt coordinates (x<0) with deliberately uneven gaps."""
    objs, x = [], -60.0
    plan = (["s"] * 2 + ["pair"] + ["s"] + ["touch3"] + ["s"] + ["dark"] + ["s"] * 2 + ["can"] +
            ["s"] + ["touch2"] + ["s"] + ["gap"] + ["s"] * 2 + ["touch2"] + ["s"] * 3 + ["touch2"] + ["s"] * 10)
    def box(x, y=None, L=None, Wd=None, col=None, kind="box", slip=1.0):
        L = L or rng.uniform(70, 150)
        Wd = Wd or rng.uniform(70, 190)
        y = y if y is not None else rng.uniform(40 + Wd / 2, BELT_W - 40 - Wd / 2)
        return dict(x=x - L / 2, y=y, L=L, W=Wd, h=rng.uniform(40, 110), ang=rng.uniform(-6, 6),
                    col=col or PALETTE[rng.integers(len(PALETTE))], kind=kind, slip=slip)
    for p in plan:
        if p == "s":
            o = box(x); objs.append(o); x -= o["L"] + rng.choice([rng.uniform(40, 180), rng.uniform(180, 450)])
        elif p == "gap":
            x -= 700
        elif p == "pair":                                        # two objects side by side
            a = box(x, y=110, Wd=120); b = box(x - 15, y=290, Wd=120); objs += [a, b]
            x -= max(a["L"], b["L"]) + 200
        elif p.startswith("touch"):                              # nose-to-tail, zero gap
            n = int(p[-1]); yc = rng.uniform(150, 250)
            for _ in range(n):
                o = box(x, y=yc + rng.uniform(-15, 15), Wd=rng.uniform(110, 150)); o["ang"] = rng.uniform(-2, 2)
                objs.append(o); x -= o["L"]
            x -= rng.uniform(200, 400)
        elif p == "can":                                         # round can that rolls back -> slips
            o = box(x, L=80, Wd=80, col=(170, 170, 185), kind="can", slip=0.72); objs.append(o); x -= 300
        elif p == "dark":                                        # low-contrast dark crate
            o = box(x, col=(48, 52, 58)); objs.append(o); x -= o["L"] + 300
    for i, o in enumerate(objs):
        o["id"] = i
    return objs

def draw_obj(sc, o):
    cx, cy = o["x"] + SX0, o["y"] + SY0
    hx, hy = -0.10 * o["h"], -0.42 * o["h"]   # top face displaced away from camera (oblique view)
    if o["kind"] == "can":
        r = o["L"] / 2
        cv2.ellipse(sc, (int(cx + 8), int(cy + 10)), (int(r + 6), int(r + 4)), 0, 0, 360, (45, 45, 45), -1, cv2.LINE_AA)
        for k in np.linspace(0, 1, 8):
            cv2.circle(sc, (int(cx + hx * k), int(cy + hy * k)), int(r), (120, 120, 130), -1, cv2.LINE_AA)
        cv2.circle(sc, (int(cx + hx), int(cy + hy)), int(r), o["col"], -1, cv2.LINE_AA)
        cv2.circle(sc, (int(cx + hx), int(cy + hy)), int(r * 0.6), (140, 140, 150), 2, cv2.LINE_AA)
        return
    rect = ((cx, cy), (o["L"], o["W"]), o["ang"])
    base = cv2.boxPoints(rect)
    top = base + np.array([hx, hy], np.float32)
    sh = base + np.array([10, 12], np.float32)
    ov = sc.copy(); cv2.fillPoly(ov, [sh.astype(np.int32)], (30, 30, 30), cv2.LINE_AA)
    cv2.addWeighted(ov, 0.45, sc, 0.55, 0, sc)                       # soft contact shadow
    col = np.array(o["col"], np.float32)
    for i in range(4):                                               # side faces
        q = np.array([base[i], base[(i + 1) % 4], top[(i + 1) % 4], top[i]])
        shade = 0.55 + 0.25 * ((i % 2) == 0)
        cv2.fillPoly(sc, [q.astype(np.int32)], tuple(int(c) for c in col * shade), cv2.LINE_AA)
    cv2.fillPoly(sc, [top.astype(np.int32)], tuple(int(c) for c in col), cv2.LINE_AA)
    cv2.polylines(sc, [top.astype(np.int32)], True, tuple(int(c * 0.7) for c in col), 1, cv2.LINE_AA)
    # packing tape running along the box (horizontal in belt coords)
    c = top.mean(0); a = math.radians(o["ang"])
    d = np.array([math.cos(a), math.sin(a)]) * o["L"] / 2; n = np.array([-math.sin(a), math.cos(a)]) * 9
    tape = np.array([c - d - n, c + d - n, c + d + n, c - d + n], np.float32)
    cv2.fillPoly(sc, [tape.astype(np.int32)], tuple(int(min(255, v * 1.15 + 15)) for v in col), cv2.LINE_AA)

# ---------------------------------------------------------------- camera
def camera_h():
    src = np.float32([[SX0, SY0], [SX0 + VIS_L, SY0], [SX0 + VIS_L, SY0 + BELT_W], [SX0, SY0 + BELT_W]])
    dst = np.float32([[175, 205], [800, 140], [935, 430], [40, 350]])
    return cv2.getPerspectiveTransform(src, dst), dst

def light(t):
    """Per-pixel light gain map factors: (global gain, left-side dim strength)."""
    g = 1.0
    left = 0.0
    if 38 <= t <= 45:
        a = min(1, (t - 38) / 0.6) * min(1, (45 - t) / 0.6)
        left = 0.5 * a
    if 50 <= t <= 52:
        g *= 1.0 + 0.18 * math.sin(2 * math.pi * 7.3 * t) * (0.6 + 0.4 * math.sin(13 * t))
    g *= 1.0 + 0.03 * math.sin(2 * math.pi * t / 17)                # slow daylight drift
    return g, left

def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    belt = make_belt()
    static = make_static()
    Hc, quad = camera_h()
    objs = schedule()
    n = int(DUR * FPS)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vign = 1.0 - 0.35 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    left_ramp = np.clip((520 - xx) / 420, 0, 1)
    raw = os.path.join(out_dir, "conveyor_cctv.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-b:v", "1100k", "-maxrate", "1300k", "-bufsize", "1000k", "-g", "50",
                           "-pix_fmt", "yuv420p", raw], stdin=subprocess.PIPE)
    off = 0.0
    gt = dict(fps=FPS, belt_speed=[], crossings=[], line_x_mm=LINE_X)
    crossed = set()
    noise = np.empty((H, W, 3), np.int16)
    for f in range(n):
        t = f / FPS
        v = belt_speed(t)
        dt = 1 / FPS
        off += v * dt
        gt["belt_speed"].append(round(v, 2))
        for o in objs:
            prev = o["x"]
            o["x"] += v * dt * o["slip"]
            if o["id"] not in crossed and prev < LINE_X <= o["x"]:
                crossed.add(o["id"])
                gt["crossings"].append(dict(frame=f, t=round(t, 3), id=o["id"], kind=o["kind"],
                                            speed=round(v * o["slip"], 1)))
        sc = static.copy()
        # belt: the visible scene spans belt mm in [-SX0, SCW-SX0]; texture moves +x with belt
        span = SCW
        sh = off % LOOP
        idx = (np.arange(span) - SX0 - sh).astype(np.int64) % LOOP
        frac = sh - math.floor(sh)
        strip = belt[:, idx]
        strip2 = belt[:, (idx - 1) % LOOP]
        sc[SY0:SY0 + int(BELT_W)] = cv2.addWeighted(strip, 1 - frac, strip2, frac, 0)
        for o in objs:
            if -SX0 - 250 < o["x"] < SCW - SX0 + 50:
                draw_obj(sc, o)
        img = cv2.warpPerspective(sc, Hc, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(62, 66, 70))
        g, left = light(t)
        gain = (vign * g * (1 - left * left_ramp)).astype(np.float32)
        img = (img.astype(np.float32) * gain[..., None]).clip(0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0.8)
        cv2.randn(noise, 0, 5)
        img = cv2.add(img.astype(np.int16), noise).clip(0, 255).astype(np.uint8)
        ts = f"2026-12-11  14:{32 + int(t) // 60:02d}:{int(t) % 60:02d}"
        cv2.putText(img, ts, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(img, "CAM-03  LINE-2 PACKING", (18, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
        ff.stdin.write(img.tobytes())
    ff.stdin.close(); ff.wait()
    with open(os.path.join(out_dir, "ground_truth.json"), "w") as fh:
        json.dump(gt, fh)
    # this is what a technician would produce with calibrate.py (click 4 belt corners, type belt width)
    cfg = dict(belt_quad_px=quad.tolist(), belt_width_mm=BELT_W, belt_length_mm=VIS_L,
               count_line_frac=0.70, flow="TL->TR")
    with open(os.path.join(out_dir, "camera_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    print(f"wrote {raw}; objects crossing line: {len(gt['crossings'])}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
