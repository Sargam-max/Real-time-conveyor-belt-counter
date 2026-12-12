"""
One-time calibration per camera (about 1 minute on site).

  python calibrate.py --source rtsp://... --width-mm 400 --length-mm 1200 --out cam03.json

Click the 4 corners of a known stretch of belt in this order:
  1. upstream, far edge   2. downstream, far edge   3. downstream, near edge   4. upstream, near edge
(1 -> 2 is the direction the belt moves). Measure that stretch with a tape: belt width and the
length between your two click positions. That is all the counter needs to report mm and mm/s.
Press r to redo, s to save.
"""
import argparse, json
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--width-mm", type=float, required=True)
ap.add_argument("--length-mm", type=float, required=True)
ap.add_argument("--line", type=float, default=0.70, help="count line position, fraction of the stretch")
ap.add_argument("--out", required=True)
a = ap.parse_args()

cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
ok, frame = cap.read()
if not ok:
    raise SystemExit("cannot read a frame")
pts = []
names = ["1 upstream/far", "2 downstream/far", "3 downstream/near", "4 upstream/near"]

def click(ev, x, y, *_):
    if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
        pts.append([float(x), float(y)])

cv2.namedWindow("calibrate"); cv2.setMouseCallback("calibrate", click)
while True:
    vis = frame.copy()
    for i, p in enumerate(pts):
        cv2.circle(vis, (int(p[0]), int(p[1])), 5, (0, 255, 255), -1)
        cv2.putText(vis, names[i], (int(p[0]) + 6, int(p[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if len(pts) == 4:
        cv2.polylines(vis, [np.int32(pts)], True, (255, 200, 0), 1)
    msg = f"click {names[len(pts)]}" if len(pts) < 4 else "s = save, r = redo"
    cv2.putText(vis, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("calibrate", vis)
    k = cv2.waitKey(30) & 0xFF
    if k == ord("r"): pts.clear()
    if k == ord("s") and len(pts) == 4: break
    if k == 27: raise SystemExit
json.dump(dict(belt_quad_px=pts, belt_width_mm=a.width_mm, belt_length_mm=a.length_mm,
               count_line_frac=a.line, flow="TL->TR"), open(a.out, "w"), indent=2)
print("saved", a.out)
