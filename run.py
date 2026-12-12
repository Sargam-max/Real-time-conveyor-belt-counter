"""
Run the conveyor counter on a video file, webcam index or RTSP URL.

  python run.py --source data/conveyor_cctv.mp4 --config data/camera_config.json --out out/demo.mp4
  python run.py --source rtsp://user:pass@10.0.0.12/stream2 --config cam03.json --show

Outputs (in --log-dir): events.csv (one row per counted object), belt_speed.csv (1 Hz), and one JSON
line per second on stdout (easy to forward to MQTT / a dashboard).
"""
import argparse, csv, json, math, os, sys, time
from collections import deque
import numpy as np
import cv2
from conveyor.counter import Config, ConveyorCounter, MM_PER_PX

GREEN, ORANGE, CYAN, WHITE, GREY, RED = (90, 220, 90), (0, 160, 255), (230, 200, 60), (245, 245, 245), (150, 150, 150), (60, 60, 235)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, txt, org, s=0.5, c=WHITE, th=1):
    cv2.putText(img, txt, org, FONT, s, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, s, c, th, cv2.LINE_AA)


class Dashboard:
    def __init__(self, ctr: ConveyorCounter, fw, fh):
        self.c, self.fw, self.fh = ctr, fw, fh
        self.W, self.H = fw + 320, fh + 186
        self.hist = deque(maxlen=int(ctr.fps * 30))
        self.flash = {}

    def draw(self, frame, st):
        c = self.c
        out = np.full((self.H, self.W, 3), 24, np.uint8)
        cam = frame.copy()
        quad = c.to_image([[0, 0], [c.cfg.belt_length_mm, 0], [c.cfg.belt_length_mm, c.cfg.belt_width_mm], [0, c.cfg.belt_width_mm]])
        cv2.polylines(cam, [quad.astype(np.int32)], True, CYAN, 1, cv2.LINE_AA)
        L = c.line_x_mm
        ln = c.to_image([[L, 0], [L, c.cfg.belt_width_mm]]).astype(np.int32)
        cv2.line(cam, tuple(ln[0]), tuple(ln[1]), (0, 230, 255), 2, cv2.LINE_AA)
        put(cam, "COUNT LINE", tuple(ln[1] + np.array([-40, 22])), 0.45, (0, 230, 255))
        for tid in list(self.flash):
            self.flash[tid] -= 1
            if self.flash[tid] <= 0:
                del self.flash[tid]
        if c.events and c.events[-1][0] == st["t"]:
            self.flash[c.events[-1][2]] = 12
        for tr in c.tracks:
            if tr.hits < 4 or tr.miss > 0:
                continue
            x0, y0, x1, y1 = tr.box
            poly = c.to_image([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).astype(np.int32)
            slip = tr.slip_frames > 6
            col = GREEN if tr.tid in self.flash else (ORANGE if slip else (WHITE if not tr.counted else (170, 220, 170)))
            cv2.polylines(cam, [poly], True, col, 2 if tr.tid in self.flash else 1, cv2.LINE_AA)
            sp = f"{abs(tr.speed) if abs(tr.speed) < 3 else tr.speed:.0f} mm/s" if math.isfinite(tr.speed) else "--"
            lab = f"#{tr.count_no}" if tr.counted and tr.count_no else f"id{tr.tid}"
            org = (int(poly[:, 0].min()), int(poly[:, 1].min()) - 6)
            put(cam, f"{lab} {sp}" + ("  SLIP" if slip else ""), org, 0.42, col)
        out[:self.fh, :self.fw] = cam

        # ---- right panel: the three numbers
        x = self.fw + 18
        put(out, "GUARDEX  LINE-2  CAM-03", (x, 30), 0.5, GREY)
        status_col = {"RUNNING": GREEN, "SLOW": ORANGE, "BELT STOPPED": RED}.get(st["status"], GREY)
        cv2.rectangle(out, (x, 44), (self.W - 18, 76), status_col, -1)
        cv2.putText(out, st["status"], (x + 10, 67), FONT, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
        put(out, "OBJECTS PASSED", (x, 112), 0.5, GREY)
        put(out, f"{st['count']}", (x, 170), 2.0, WHITE, 3)
        put(out, f"{st['per_min']:.0f} / min", (x + 150, 168), 0.6, GREY)
        put(out, "BELT SPEED", (x, 214), 0.5, GREY)
        put(out, f"{st['belt_mm_s']:.0f}", (x, 266), 1.6, CYAN, 3)
        put(out, "mm/s", (x + 125, 262), 0.6, CYAN)
        put(out, f"= {st['belt_m_min']:.1f} m/min", (x + 180, 262), 0.5, GREY)
        put(out, "OBJECT SPEEDS (live)", (x, 306), 0.5, GREY)
        yy = 332
        for o in sorted(st["objects"], key=lambda o: -o["id"])[:6]:
            sp = "--" if o["speed_mm_s"] is None else f"{(0.0 if abs(o['speed_mm_s']) < 3 else o['speed_mm_s']):.0f} mm/s"
            put(out, f"id{o['id']:<4} {sp}" + ("   SLIP" if o["slip"] else ""), (x, yy), 0.5, ORANGE if o["slip"] else WHITE)
            yy += 22
        put(out, "LAST COUNTED", (x, 478), 0.5, GREY)
        yy = 502
        for e in c.events[-3:][::-1]:
            put(out, f"#{e[1]:<3} t={e[0]:5.1f}s  {e[3]:.0f} mm/s" + (" SLIP" if e[5] else ""), (x, yy), 0.45, ORANGE if e[5] else WHITE)
            yy += 20
        put(out, f"proc {st['proc_ms']:.1f} ms/frame  (~{1000 / max(st['proc_ms'], 0.1):.0f} fps CPU)", (x, self.H - 16), 0.42, GREY)

        # ---- bottom-left: rectified top-down view the algorithm works in
        rect = c.last_rect.copy()
        cv2.rectangle(rect, (0, 0), (rect.shape[1] - 1, c.lane - 1), CYAN, 1)
        cv2.rectangle(rect, (0, rect.shape[0] - c.lane), (rect.shape[1] - 1, rect.shape[0] - 1), CYAN, 1)
        lx = int(c.line_x_mm / MM_PER_PX)
        cv2.line(rect, (lx, 0), (lx, rect.shape[0]), (0, 230, 255), 1)
        for b in c.last_blobs:
            bx = [int(v / MM_PER_PX) for v in b["box"]]
            cv2.rectangle(rect, (bx[0], bx[1]), (bx[2], bx[3]), GREEN, 1)
        rw = 480; rh = int(rect.shape[0] * rw / rect.shape[1])
        rr = cv2.resize(rect, (rw, rh))
        oy = self.fh + 20
        out[oy:oy + rh, 10:10 + rw] = rr
        put(out, "top-down (rectified, mm grid) | cyan = belt-speed lanes", (10, self.fh + 16), 0.42, GREY)

        # ---- bottom-right: belt speed history
        self.hist.append(st["belt_mm_s"])
        gx0, gy0, gw, gh = 510, self.fh + 28, self.W - 530, 135
        cv2.rectangle(out, (gx0, gy0), (gx0 + gw, gy0 + gh), (50, 50, 50), 1)
        vmax = max(250.0, max(self.hist) * 1.1)
        for v in (0, 100, 200):
            yv = int(gy0 + gh - v / vmax * gh)
            cv2.line(out, (gx0, yv), (gx0 + gw, yv), (45, 45, 45), 1)
            put(out, f"{v}", (gx0 + 4, yv - 3), 0.35, GREY)
        if len(self.hist) > 1:
            pts = np.array([[gx0 + int(i * gw / self.hist.maxlen), int(gy0 + gh - v / vmax * gh)] for i, v in enumerate(self.hist)], np.int32)
            cv2.polylines(out, [pts], False, CYAN, 2, cv2.LINE_AA)
        put(out, "belt speed, last 30 s (mm/s)", (gx0, self.fh + 16), 0.42, GREY)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", help="write annotated video here")
    ap.add_argument("--log-dir", default="out")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--fps", type=float, help="override if the stream reports a wrong fps")
    a = ap.parse_args()
    cfg = Config.from_json(json.load(open(a.config)))
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.source}")
    fps = a.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ctr = ConveyorCounter(cfg, fps)
    dash = Dashboard(ctr, fw, fh) if (a.out or a.show) else None
    os.makedirs(a.log_dir, exist_ok=True)
    ev_f = open(os.path.join(a.log_dir, "events.csv"), "w", newline=""); ev = csv.writer(ev_f)
    ev.writerow(["t_s", "count", "track_id", "object_speed_mm_s", "belt_speed_mm_s", "slip"])
    bs_f = open(os.path.join(a.log_dir, "belt_speed.csv"), "w", newline=""); bs = csv.writer(bs_f)
    bs.writerow(["t_s", "belt_speed_mm_s", "status", "count"])
    writer = None
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (dash.W, dash.H))
    i, n_ev, wall0 = 0, 0, time.perf_counter()
    per_frame = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        st = ctr.process(frame, t)
        per_frame.append(dict(t=t, belt=st["belt_mm_s"], count=st["count"]))
        while n_ev < len(ctr.events):
            ev.writerow(ctr.events[n_ev]); n_ev += 1
        if i % int(round(fps)) == 0:
            bs.writerow([st["t"], st["belt_mm_s"], st["status"], st["count"]])
            print(json.dumps({k: st[k] for k in ("t", "count", "belt_mm_s", "status", "per_min")}), flush=True)
        if dash:
            vis = dash.draw(frame, st)
            if writer: writer.write(vis)
            if a.show:
                cv2.imshow("guardex conveyor", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        i += 1
    ev_f.close(); bs_f.close()
    if writer: writer.release()
    json.dump(per_frame, open(os.path.join(a.log_dir, "per_frame.json"), "w"))
    pm = np.array(ctr.proc_ms) if ctr.proc_ms else np.array([0])
    print(f"done: {i} frames, count={ctr.count}, mean algorithm time {np.mean([*ctr.proc_ms]):.2f} ms/frame", file=sys.stderr)


if __name__ == "__main__":
    main()
