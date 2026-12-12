"""Compare counter output with the synthetic ground truth. Usage: python tools/evaluate.py data/ground_truth.json out/"""
import csv, json, sys
import numpy as np

gt = json.load(open(sys.argv[1]))
out = sys.argv[2]
pf = json.load(open(f"{out}/per_frame.json"))
ev = list(csv.DictReader(open(f"{out}/events.csv")))
fps = gt["fps"]

true_n, pred_n = len(gt["crossings"]), len(ev)
print(f"COUNT      true {true_n}   predicted {pred_n}   error {pred_n - true_n:+d}")

# match each counted event to the nearest true crossing in time (<0.6 s), one-to-one
used, matched, spd_err = set(), 0, []
for e in ev:
    t = float(e["t_s"])
    best = None
    for j, c in enumerate(gt["crossings"]):
        if j in used: continue
        d = abs(c["t"] - t)
        if d < 0.6 and (best is None or d < best[0]): best = (d, j)
    if best:
        used.add(best[1]); matched += 1
        c = gt["crossings"][best[1]]
        spd_err.append((float(e["object_speed_mm_s"]) - c["speed"], c["kind"], c["speed"], float(e["object_speed_mm_s"])))
print(f"           matched in time {matched}/{true_n}, false counts {pred_n - matched}, missed {true_n - matched}")
missed = [c for j, c in enumerate(gt["crossings"]) if j not in used]
for c in missed: print(f"           missed: t={c['t']}s kind={c['kind']}")

if spd_err:
    e = np.array([s[0] for s in spd_err])
    rel = np.array([abs(s[0]) / max(s[2], 1) for s in spd_err])
    print(f"OBJECT SPD MAE {np.mean(np.abs(e)):.1f} mm/s, median rel err {100 * np.median(rel):.1f}%")
    for s in spd_err:
        if s[1] == "can": print(f"           slipping can: true {s[2]:.0f} mm/s, measured {s[3]:.0f} mm/s")

bt = np.array(gt["belt_speed"][:len(pf)])
bp = np.array([p["belt"] for p in pf])
skip = int(fps)  # first second: no previous frame / smoothing warm-up
err = np.abs(bp[skip:] - bt[skip:])
print(f"BELT SPEED MAE {err.mean():.1f} mm/s, p95 {np.percentile(err, 95):.1f} mm/s "
      f"(range 0-{bt.max():.0f} mm/s)")
stop = bt[skip:] == 0
print(f"           while stopped: reported 0 on {100 * np.mean(bp[skip:][stop] == 0):.0f}% of frames")
for name, (a, b) in {"steady 180": (3, 11), "stop": (27, 30.5), "fast 230": (36, 47), "lights fail": (38.5, 44.5), "flicker": (50, 52)}.items():
    s = slice(int(a * fps), int(b * fps))
    print(f"           {name:12s} MAE {np.mean(np.abs(bp[s] - bt[s])):.1f} mm/s")
