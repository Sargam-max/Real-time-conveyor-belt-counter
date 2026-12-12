# Plan of action: real-time conveyor counter

**Goal:** from one fixed CCTV camera, report live (1) the number of objects that have passed, (2) the speed of each object, and (3) the belt speed. It has to run on a small edge box next to the camera.

## 1. Approach

The belt is flat and the camera does not move, so a learned detector is not needed for these three numbers. Geometry, motion and a little tracking are enough. Everything runs on CPU with OpenCV and NumPy, with no model weights and no GPU.

| Step | What it does | Why it handles the real line |
|---|---|---|
| **Calibrate once** | A technician clicks 4 belt corners and types the belt width and the length between the clicks. This gives a homography to a top-down strip where 1 px = 2 mm. | All speeds come out in real mm/s and m/min, and an off-angle camera is fine. |
| **Belt speed** | Phase correlation of the two belt-edge lanes between frames, refined over a 6-frame baseline. | It reads the belt surface itself, so it works with no products on the belt, reads a true 0 when the belt stops, and is not fooled by objects. |
| **Find objects** | A belt background model, updated only while the belt moves. It uses per-column lighting gain, hysteresis thresholds, and an edge cue for dark products. | Stopped products are not absorbed into the background. Lights failing or flickering does not create false objects. |
| **Separate touching objects** | Seam cut (a strong edge across the blob), neck and notch cuts (a waist between objects side by side), and a watershed for thin bridges. A cut is accepted only if both pieces are solid. | Objects touching nose-to-tail or side by side are counted separately. |
| **Track** | Each track is predicted forward by the measured belt shift, then matched to the nearest blob. When two objects merge into one blob, both tracks coast on the belt prediction. | Tracking stays stable through uneven spacing, slowdowns, full stops and merges. |
| **Count** | A confirmed track whose centre crosses the count line going downstream is counted once. | No double counts, and objects that are already past the line at startup are ignored. |
| **Object speed** | Phase correlation of the object's own image patch over 0.4 s, cross-checked against a fit of its outline position. | Speed comes from the object's own surface, so a slipping or stuck object reads differently from the belt and is flagged **SLIP**. |

## 2. Outputs

- A live dashboard overlay showing the count, objects per minute, belt speed, live object speeds, status (RUNNING / SLOW / BELT STOPPED) and SLIP alerts.
- `events.csv` with one row per counted object (time, speed, belt speed, slip flag).
- `belt_speed.csv` at 1 Hz.
- One JSON line per second on stdout, ready to forward over MQTT to a plant dashboard.

## 3. Test plan

Hard cases are built into the test footage on a fixed timeline: uneven gaps, objects touching nose-to-tail and side by side, a dark crate on a dark belt, a can that slips, a slowdown, a full 4.5 s stop, a bank of lights failing and flicker. Exact ground truth is recorded, and I measured count precision and recall, belt-speed error and object-speed error on 5 random layouts (2 of them held out).

## 4. Deploying it on a real line tomorrow

1. **Site survey.** Use an existing camera with a view of about 1–1.5 m of belt. Put reflective tape marks on the belt edge if the belt is featureless.
2. **Calibrate.** Run `calibrate.py`: 4 clicks and a tape measure, about 1 minute.
3. **Shadow run.** Run for one shift and compare against the line's PLC counter or a manual tally. Tune `min_len_mm` and the area threshold to the product.
4. **Go live.** Run at the camera's frame rate on the edge box, publish over MQTT and send alerts for stop, slow and slip.
5. **Upgrade only if needed.** If a line has products that are hard to separate (identical items packed edge to edge, black on black), replace only the "find objects" step with a small INT8 detector (YOLO-nano or NanoDet class) trained on about 300 frames from that camera. Belt speed, tracking and counting stay the same.
