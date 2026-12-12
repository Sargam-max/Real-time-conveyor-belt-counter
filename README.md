# Real-time conveyor counter (Guardex AI assignment, Task 1)

From one fixed, off-angle CCTV camera this reports, live:

1. **Objects passed**: the count, plus objects per minute
2. **Speed of each object** in mm/s, with a **SLIP** flag when an object moves differently from the belt
3. **Belt speed** in mm/s and m/min, with a status of RUNNING / SLOW / BELT STOPPED

It uses only OpenCV and NumPy. There is no neural network, no GPU and no model download. The algorithm takes about **13 ms per frame on one core** of a 2.3 GHz cloud Xeon at 960×540. The work happens on a 600×200 top-down strip, so the cost does not grow with camera resolution.

`demo_conveyor_counter.mp4` shows it running. See `PLAN.md` for the plan of action.

## Run it

```bash
pip install -r requirements.txt

# on the included test footage
python run.py --source data/conveyor_cctv.mp4 --config data/camera_config.json --out out/demo.mp4

# on a real camera: calibrate once (4 clicks + tape measure), then run live
python calibrate.py --source rtsp://user:pass@CAM_IP/stream --width-mm 400 --length-mm 1200 --out cam.json
python run.py --source rtsp://user:pass@CAM_IP/stream --config cam.json --show
python run.py --source 0 --config cam.json --show          # USB webcam / phone-as-webcam
```

The run writes `out/events.csv` (one row per counted object) and `out/belt_speed.csv` (1 Hz), and prints a JSON status line every second.

## Layout

```
conveyor/counter.py        the algorithm (rectify, belt speed, foreground, split, track, count, speeds)
run.py                     video/RTSP/webcam loop, dashboard overlay, CSV + JSON output
calibrate.py               one-time 4-click camera calibration
tools/make_test_video.py   generates the CCTV-style test footage + exact ground truth
tools/evaluate.py          scores a run against ground truth
data/                      test footage, its ground truth, its calibration file
out/                       outputs of the demo run (events, belt speed log, evaluation)
```

## How it works

The six steps below are summarised in PLAN.md; the comments at the top of `counter.py` cover them in more detail.

- **Rectify to millimetres.** A homography from 4 clicked belt corners maps the belt to a top-down strip at 2 mm/px. From then on every distance is in mm, so speeds are real speeds whatever the camera angle.
- **Belt speed from the belt itself.** Phase correlation runs on the two thin strips along the belt edges (frame t−1 against t), then is refined against frame t−6 to remove the sub-pixel bias. It works when the belt is empty and reads exactly 0 when the belt stops.
- **Foreground that survives a factory.** The background is updated only while the belt moves, so products sitting on a stopped belt don't fade into it. A per-column lighting gain absorbs a bank of lights failing or flicker. Hysteresis plus an edge cue catch dark products on a dark belt.
- **Touching objects.** Three cuts separate them: a seam cut (an edge running across the whole blob), neck and notch cuts (a waist between objects side by side) and a watershed for thin bridges. A cut is kept only if both pieces are solid, box-like shapes.
- **Tracking with the belt as the motion model.** Each track is moved forward by the measured belt shift before matching, so slowdowns, stops and restarts are handled without any tuning. When two objects merge into one blob, both tracks coast on the belt prediction.
- **Object speed from the object's own surface.** Phase correlation of the object's image patch over 0.4 s is cross-checked with a fit of its outline position. A slipping or jammed product therefore shows its true speed rather than the belt's.

## Results on the test footage

The test footage is 60 s at 25 fps and 960×540, H.264 at about 1.1 Mbit/s, with an off-angle camera, noise, vignette and an OSD timestamp. Each video contains: uneven gaps; 3 boxes touching nose-to-tail; two pairs touching nose-to-tail; a side-by-side pair; a dark crate on the dark belt; a can that slips at 72 % of belt speed; a slowdown from 180 to 95 mm/s; a full 4.5 s stop and restart; a run at 230 mm/s; one bank of lights failing; flicker. The ground truth is exact.

5 random layouts were tested. Layouts 101 and 202 were generated only after the counting logic was frozen.

| Layout | True | Counted | Correct | False | Missed |
|---|---|---|---|---|---|
| 7 (demo video) | 27 | 28 | 27 | 1 | 0 |
| 11 | 29 | 27 | 27 | 0 | 2 |
| 23 | 27 | 28 | 27 | 1 | 0 |
| 101 (held out) | 26 | 25 | 25 | 0 | 1 |
| 202 (held out) | 27 | 25 | 24 | 1 | 3 |
| **Total** | **136** | **133** | **130 (95.6 % recall)** | **3 (97.7 % precision)** | **6** |

- **Belt speed:** mean error 3.1 mm/s over the whole run. It is 1.3–1.6 mm/s in steady running, including while the lights fail and flicker. The larger errors come only from the smoothing lag during ramps. It reads 0 on 100 % of the frames where the belt is stopped.
- **Object speed** (at the moment of counting): mean error 3.7–5.5 mm/s, with a median relative error of about 0.5 %. The slipping can measures 166 mm/s against 166 mm/s true while the belt runs at 230, and it is flagged SLIP.

Re-run the numbers with: `python tools/make_test_video.py data && python run.py ... --log-dir out && python tools/evaluate.py data/ground_truth.json out`
(`SEED=101 python tools/make_test_video.py data_seed101` gives another layout).

## What still fails (honest list)

- **Dark product touching another product.** A dark crate on a dark belt sometimes splits into two pieces and gives an extra count, or merges with its neighbour. Most of the false and missed counts above are this case or a side-by-side pair that never visibly separates.
- **The test footage is rendered**, not filmed, so that the hard cases happen on cue and the ground truth is exact. The pipeline reads only the video plus the 4-click calibration, so it runs unchanged on real footage. It has not been tuned on a real belt yet, and the first thing to do on site is a shadow run against the PLC count.
- **Belt speed needs some texture near the belt edge.** Seams, wear or a strip of tape is enough. A perfectly uniform new belt needs tape marks, which are common on lines anyway.

**Fix if a line needs it:** swap only the "find objects" step for a small INT8 detector (YOLO-nano or NanoDet class, about 1–3 M parameters) trained on a few hundred frames from that camera. Belt speed, tracking, counting and slip detection stay as they are.
