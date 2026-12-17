# Track-gate signals: size, travel, shape, min_obs, entry/exit, heartbeat

The track gate decides which 8 s windows go to the captioning model. It asks one question per window:
**does any person, vehicle or animal in it do something?** It answers with a few numbers per
(window, track), computed only from that track's boxes in that window.

- Code: `src/anveshan/ingest/track_activity.py` (signals), `src/anveshan/ingest/gate.py::track_pass` (rule)
- Chosen gate (2026-12-16): `trk_t0.25_s0.3_e1_o10_c0.3_pva_hb1`
- Results: `runs/gate/impact/track/metrics/20261215-130058_55d751a/summary.md`

## Inputs

Ingest samples **5 frames per second** (`perception.sample_fps`) and runs YOLO11m + ByteTrack. Every
detection is a box `(x1, y1, x2, y2)` with a class, a confidence and a **track ID** (the tracker's claim
that this box is the same object as an earlier box). An 8 s window holds up to **40 boxes per track**.

Two filters come first:

- **`c0.3`:** only boxes with confidence ≥ 0.3 are used ("strong" boxes). Weaker boxes are often
  half-hidden or misdetected, and their edges jump.
- **`pva`:** only people, vehicles (bicycle, car, motorcycle, bus, truck) and animals count. A chair, TV
  or cup never makes a window active.

## The rule for the chosen gate

A window is kept if **any** person, vehicle or animal track in it has:

- **≥ 10 strong boxes** in the window, **and** (travel ≥ 0.25 **or** shape ≥ 0.3), **or**
- an **entry or exit** in the window, of a track lasting **≥ 1 s** with mean confidence ≥ 0.3,

**or** if the window is a **heartbeat** window (one every 30 s).

Every number is in body sizes, box counts or seconds. None is a quantile of a dataset.

---

## Size: the ruler

```
size = √(median width × median height)      # in pixels, over the track's strong boxes in the window
```

Example: a person 40 px wide and 100 px tall has size √(40 × 100) = **63 px**.

Size is not a threshold. It is the **unit**: travel and shape are measured in body sizes, not pixels.

### How the formula was chosen

Don't start from a formula. Write what size has to do, then keep the candidates that do it.

1. **It must be a length in pixels that grows with the object on screen.** Travel is a distance in
   pixels. Divided by another length in pixels, it becomes a pure number ("how many body sizes"). Area
   (w × h) alone fails: it is px², so travel / area would still change with distance. **The square root
   turns the area back into a length**: the side of a square with the same area as the box. Make the
   box 2× bigger on screen, and the area grows 4× while √area grows 2×, exactly like travel.

   Candidates that pass: width, height, max(w, h), (w + h)/2, diagonal √(w² + h²), √(w × h).

2. **For one fixed shape, all candidates differ only by a constant factor.** For a person 2.2× taller
   than wide, height = 1.48 × √(w × h). A threshold of 0.25 with √(w × h) is the same as 0.17 with
   height, so the threshold absorbs the factor. **The formula matters only where shapes differ**, and on
   dev they do:

   | Class | Height ÷ width (median) | √(w×h) ÷ width |
   |---|---|---|
   | person | 2.2 (tall) | 1.49 |
   | car | 0.58 (wide) | 0.76 |

3. **Tall and wide objects must be treated fairly.** Width alone makes the same movement count about 2×
   more for a person than for a car, and height alone does the opposite. With one threshold for every
   class, one class would trigger too easily and the other too rarely. √(w × h) is symmetric: 40×100
   and 100×40 both give 63. The arithmetic mean and the diagonal are symmetric too, but they lean
   toward the long side.

4. **It must stay steady when posture changes.** Raising an arm might take the width from 40 to 60
   (+50%), but √(w × h) changes only 22%. Taking the **median** box over the window then keeps size
   nearly constant, so the ruler doesn't stretch while you measure.

5. **Check on data.** `travel_w` (travel divided by width alone) is stored next to `travel` for that
   comparison. √(w × h) was kept in Part A.

General method: check the units, decide what must not change the result (distance, resolution,
orientation), list the candidates that pass, choose on the cases where they disagree, and test those
cases on data.

---

## 1. Travel: "did the object move across the scene?"

```
centre_i = box centre of strong box i
m        = median centre (median of x, median of y)
d_i      = |centre_i − m|                         # pixels
travel   = p90(d_i) / size                        # body sizes
```

**Example A, a person standing at a counter (size 63 px).** The centre wobbles 1–3 px because box
edges flicker. p90 ≈ 3 px, so travel = 3 / 63 = **0.05**. (Real dev values: standing person 0.03,
parked car 0.04–0.07.)

**Example B, a person walking across the frame (size 63 px).** The centre moves 180 px. The median is
the middle of the path, so distances run from 0 to about 90 px. p90 ≈ 80 px, so travel ≈ **1.3**.
(Real: walking person 3.0, driving car 1.12.)

**Example C, a man drawing a gun (Shooting046 #6).** He mostly stands. As he turns and extends his arm,
the box's centre shifts toward the arm. Real value: travel **0.30**, just above 0.25.

### Why divide by size

The same real movement covers different numbers of pixels depending on where the object is:

| | Box on screen | One 0.5 m step, in px | ÷ size |
|---|---|---|---|
| Person 5 m from the camera | 120 × 300 | 60 px | 0.32 |
| Same person, 30 m away | 20 × 50 | 10 px | 0.32 |
| Same scene, camera at 2× resolution | 240 × 600 | 120 px | 0.32 |

A pixel threshold such as "moved ≥ 20 px" fires for the near person and misses the far one, and it would
need re-tuning per camera. In body sizes, the threshold has a physical meaning, **"moved a quarter of
its own body"**, and the camera, the distance and the resolution cancel out.

### Design choices

- **Distance from the median, not first vs last.** A person who walks to a car and back ends where
  they started, so first-vs-last gives about 0. Distance from the median catches the out-and-back.
- **p90, not the maximum.** A tracker sometimes jumps to a neighbour for one frame, giving a box 100 px
  away. With 40 boxes, p90 ignores the 4 most extreme, so one glitch can't make a still person look
  active.
- **The percentile is within one track and one window.** It never runs across windows, videos or the
  dataset (compare [motion-gate-quantiles.md](motion-gate-quantiles.md)).

**Threshold: 0.25.** Still objects sit at 0.02–0.07; walking and driving are above 1. 0.25 is at the
low end of that gap on purpose, to catch in-place action.

---

## 2. Shape: "did the box change shape?"

Some actions barely move the centre but change the box: raising an arm (wider), crouching or falling
(shorter), bending into shelves, a car door opening.

```
shape_w = (p90(widths)  − p10(widths))  / median(width)
shape_h = (p90(heights) − p10(heights)) / median(height)
shape   = max(shape_w, shape_h)
```

**Example D, a person standing still (width 40 px).** Widths flicker between 37 and 44 px:
p10 = 38, p90 = 43, so shape = (43 − 38) / 40 = **0.12**. (Real: parked car 0.12–0.13.)

**Example E, the same person raising an arm with a gun.** For about a third of the window the box widens
to 55–60 px: p10 = 38, p90 = 58, so shape = (58 − 38) / 40 = **0.50**. (Real: fight "falling" 0.44,
Shooting039 #1 0.47, Vandalism036 #2 shelf pushing 0.49.)

- **p90 − p10, not max − min:** the 10% most extreme boxes at each end are ignored.
- **Width and height separately, take the larger:** arm movements show in width, crouching and
  falling in height.

**Threshold: 0.3.** This is the thin margin. Edge flicker on still objects reaches **0.15–0.25 shape**
at the 90th percentile (table below), so the gap between "still" and "pulling a gun" is only about
0.1–0.3. (A minimum box size for shape was considered and set to 0, because the jitter tail doesn't
shrink for smaller boxes; `shape_min_size_px: 0`.)

---

## 3. Minimum observations (`o10`)

Travel and shape count only if the track has **≥ 10 strong boxes in the window** (2 s of 8 s at 5 fps).

With 3 boxes, "p90" is just the largest of 3 numbers, which is noise. The real "standing person"
sanity track had only 3 strong boxes. Without this rule, three jittery boxes could cross 0.25 by chance.

The cost: 37% of (window, track) pairs on dev have fewer than 10 boxes. These are people crossing a
corner, tracks lost by the detector, objects at the window's edge. They can still trigger the gate, but
only through entry/exit ("tracked too briefly" in the failure analysis).

---

## 4. Entry and exit (`e1`)

This uses the **whole track's lifetime**, not the boxes in the window:

- **Entry:** the track's first box falls in this window (the object appeared here).
- **Exit:** the track's last box falls in this window (the object disappeared here).
- **Exception:** a first box at the video's first sampled frame is not an entry (the object was already
  there). The same goes for a last box at the last frame, which is not an exit.

An entry or exit counts only if the track lasted **≥ 1 s** overall (`e1`; `e3` needs 3 s) and its mean
confidence is ≥ 0.3.

**Example F, Shooting039 #3 (a man shoots another), window 3:**

- Person tracks 3 and 19 **exit** in this window, after lasting 22.4 s and 11.4 s. That counts, so the
  window is kept.
- Motorcycle tracks 31 (0.6 s) and 36 (0.0 s) also "enter and exit". They're flicker (detections that
  blink on and off), and the 1 s rule ignores them.
- The people's travel and shape stayed below the thresholds (0.18 / 0.21). **Entry/exit is the only
  reason this event survives the chosen gate.** Vandalism036 #1 is the same case.

**Why it exists:** someone crossing a corner may never give 10 strong boxes, but "someone arrived" or
"someone left" is exactly what an investigator asks about.

**Weakness:** a track also ends when the tracker *loses* someone. If they're hidden longer than
`perception.tracker.lost_track_s` (2 s), the old track ends and a new one starts, which looks like an
exit and an entry. Entry/exit fires in **33% of quiet windows**, making it the noisiest signal; that is
why `e1` costs more than `e3`.

---

## 5. Heartbeat (`hb1`)

Regardless of the signals, the gate keeps the window nearest to every multiple of **30 s**
(`gate.heartbeat_s`). With a 6 s stride, that's 1 window in 5: **20% of footage even when nothing moves**.

It's a safety net for what the tracker never sees as active: fire and smoke (no person, vehicle or animal
class), objects never tracked, slow changes. It rescued Explosion015, whose burning car was detected but
never tracked. It is also why the chosen gate costs about $12 per day on a still camera instead of
about $4 ([cost-model.md](cost-model.md)).

---

## Worked window: a shop, 8 s

| Object | Strong boxes | Travel | Shape | Entry/exit | Active? |
|---|---|---|---|---|---|
| Parked car outside | 40 | 0.05 | 0.12 | no | no: still |
| Clerk behind the counter | 40 | 0.04 | 0.15 | no | no: still |
| Customer reaching onto a high shelf | 35 | 0.20 | 0.38 | no | **yes: shape ≥ 0.3** |
| Shadow detected as a "person" for 0.4 s | 2 | n/a | n/a | enters and exits | no: track < 1 s |

One active track is enough, so the window is kept. Without the customer, it would be skipped, unless it
is a heartbeat window.

---

## Do the thresholds depend on resolution?

**For real motion: no.** Double the resolution, and the travel in pixels and the size in pixels both
double, so the ratio doesn't change. The thresholds don't scale with frame size, linearly or otherwise.

**For noise: yes, through pixels on the object.** Box edges jitter by roughly a fixed number of pixels
(1–3 px), so jitter after dividing by size ≈ (a few px) / size, and small boxes look jumpier. Still
tracks on dev (travel < 0.15), by box size:

| Box size | Median travel jitter | Median shape jitter | Shape jitter p90 |
|---|---|---|---|
| < 30 px | 0.042 | 0.098 | 0.24 |
| 30–60 px | 0.019 | 0.050 | 0.25 |
| 60–120 px | 0.018 | 0.044 | 0.29 |
| ≥ 120 px | 0.001 | 0.004 | 0.02 |

- The **typical** jitter falls roughly like 1/size: the fixed-pixel effect.
- The **tail** stays around 0.24–0.29 up to 120 px. Pixel quantisation doesn't explain it: occlusion,
  people shifting their weight, a box briefly covering two people. This tail is the thin margin.
- What matters is the pixels on the object (resolution × distance × zoom), not the frame size. YOLO
  also resizes every frame to 640 px (`perception.detector.imgsz`), so a 4K camera gives the detector no
  more pixels than 1080p.
- UCA is mostly 320×240 (upscaled to 640), and the median dev person is about 52 px. Most real CCTV is
  720p–1080p, which gives the detector about 1.5–2× more pixels per object, so jitter should fall and
  the margin improve. The risks are tiny or distant objects, night footage and heavy compression.

**What the thresholds *do* depend on.** Re-check them if any of these changes:

- **window length** (`windows.length_s`, 8 s): travel is measured over the window, so a longer window
  gives a slow walker more travel;
- **sampling rate** (`perception.sample_fps`, 5): `o10` means 2 s only at 5 fps;
- **detector and tracker**: their box jitter sets the noise floor.

---

## Where the numbers come from

| What | Key |
|---|---|
| Thresholds of a track gate (when `gate.mode: track`) | `gate.track.{classes, min_conf, min_obs, travel_min, shape_min, shape_min_size_px, entry_min_track_s}` |
| Heartbeat | `gate.heartbeat`, `gate.heartbeat_s` |
| The evaluated shortlist (incl. the chosen gate) | `eval.gate_impact_track.shortlist` |
| Analysis settings (sanity cases, class groups) | `eval.track_gate` |
| Gate ID format | `trk_t{travel}_s{shape}_e{entry/exit min track s}_o{min_obs}_c{min_conf}_{classes}_hb{0/1}`; `off` = not used |

Sources: Part A signals run `runs/gate/sweep/track_signals/20261215-121453_55d751a` (`sanity.csv`,
`shape_jitter_still.csv`, `signals.parquet`).
