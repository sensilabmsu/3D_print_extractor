# Road-Test Extractor — Documentation

**Measuring a 3D print that was made while driving.**

A Bambu Lab A1 printer was bolted into a moving truck and filmed with a fixed
camera while it printed a 90° pipe elbow in black PLA. Six MP4 recordings cover
the session. A ROS 2 IMU and a phone GPS logged the road at the same time.

This program watches those videos and answers, frame by frame:

- **How tall is the object right now?** (in millimetres, not pixels)
- **Which printed layer is it on?**
- **Did anything go wrong — and exactly when?**
- **What did the finished part look like in 3D?**
- **Was the road rough at that moment?**

The end product is a **defect report**: a set of figures naming every defect,
timestamped to the second on the wall clock, with the video frame showing what
it looked like.

---

## Table of contents

1. [Quick start](#1-quick-start)
2. [What each script does](#2-what-each-script-does)
3. [The workflow, step by step](#3-the-workflow-step-by-step)
4. [How to read the outputs](#4-how-to-read-the-outputs)
5. [Configuration](#5-configuration)
6. [How defect detection works](#6-how-defect-detection-works)
7. [Every output file](#7-every-output-file)
8. [Extending the program](#8-extending-the-program)
9. [Troubleshooting](#9-troubleshooting)
10. [Project status and known limits](#10-project-status-and-known-limits)
11. [Training the segmentation model (Roboflow workflow)](#11-training-the-segmentation-model-roboflow-workflow)

---

## 1. Quick start

### Install (once)

```bash
cd "/Users/prashidha/Desktop/Road test/extractor" #Change with your directory path

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Check it worked:

```bash
.venv/bin/python -c "import torch, ultralytics, cv2, trimesh, skimage; \
print('GPU (Apple MPS) available:', torch.backends.mps.is_available())"
```

Run everything through `.venv/bin/python`, or `source .venv/bin/activate` first.

### Process a video (one command)

```bash
.venv/bin/python scripts/run_all.py --video 3.54pm
```

That is the whole program. `run_all.py` knows the stage order, skips anything
already up to date, and stops with a clear message if a stage fails. First run
on a fresh video takes roughly **40 minutes**; afterwards it re-runs only what
your change actually affected.

### See what it would do, without doing it

```bash
.venv/bin/python scripts/run_all.py --video 3.54pm --status
```

```
  Pipeline state for 3.54pm_video

      stage               status        cost     note
  ----------------------------------------------------------------------
  01  extract_frames      ✓ up to date  ~3 min   also fills label_pool/
  02  stabilize           ✓ up to date  ~8 min   check debug_stab.mp4 after
  05  run_seg             ✓ up to date  ~15 min  the slow one
  07  nozzle_gap          ● stale       ~1 min   segmentation.parquet is newer
  08  layers              ● stale       ~1 min   segmentation.parquet is newer
  ...
```

### Read the answer

```bash
open output/3.54pm_video/defect_report.html
```

### The other things you may want

```bash
# list every stage in the project
.venv/bin/python scripts/run_all.py --list

# skip the slowest signal (stringing) — finishes in a couple of minutes
.venv/bin/python scripts/run_all.py --video 3.54pm --fast

# redo from a stage onward, or just one stage
.venv/bin/python scripts/run_all.py --video 3.54pm --from 10
.venv/bin/python scripts/run_all.py --video 3.54pm --only 13

# every configured video
.venv/bin/python scripts/run_all.py
```


---

## 2. What each script does

**You normally run only `run_all.py`.** This table is so you know what it is
running on your behalf, and so you can run one stage on its own when you need to.

Every script takes `--config` and (except 01/03/04) `--video <substring>`.

### The pipeline — run in this order (`run_all.py` does it for you)

| # | Script | What it does | Needs the video? | Time |
|---|---|---|---|---|
| 01 | `extract_frames.py` | Walks the video, scores every frame for blur, picks the sharpest early frame as the geometric reference, and saves sample frames for labelling | yes | ~3 min |
| 02 | `stabilize.py` | Works out and removes the camera shake, so later stages compare like with like | yes | ~8 min |
| 05 | `run_seg.py` | Runs the trained model on every frame to find the **bed**, **nozzle tip**, **printed object** and **toolhead** | yes | ~15 min |
| 07 | `nozzle_gap.py` | Measures the apparent gap between the nozzle and the top of the part | no | ~1 min |
| 08 | `layers.py` | Converts the object's pixels into **millimetres**, and finds where each printed layer starts | no | ~1 min |
| 09 | `reconstruct.py` | **Reconstructs the printed part** layer by layer — width at every layer, dimensions, volume, and a 3D solid | yes | ~3 min |
| 10 | `defects.py` | **Measures** the defect signals — surface roughness, wall wobble, stringing | yes | ~10 min |
| 11 | `solidify.py` | Older single-silhouette 3D solid; kept for its `--fresh` / `--offline` modes | no | ~2 min |
| 12 | `defect_report.py` | **Decides** what counts as a defect, timestamps it, and draws the report | a little | ~1 min |

Note the split between **10** and **13**: stage 10 measures and is slow, stage
13 judges and is instant. You can retune thresholds and rebuild the whole report
in seconds without touching the video again.

### One-off and optional — not run by `run_all.py`

| # | Script | What it does | When you need it |
|---|---|---|---|
| 03 | `autolabel.py` | Creates training labels automatically (text prompt → boxes → masks) | Only when adding a new class or new footage |
| 04 | `train_seg.py` | Fine-tunes the YOLO segmentation model | After correcting labels; takes hours |
| 06 | `calibrate.py` | Click the four bed corners by hand for a manual scale | Only if automatic bed detection fails |

### The library behind them (`fe/`)

You do not run these; the scripts import them. Put algorithms here, plumbing in
`scripts/`.

| Module | Responsibility |
|---|---|
| `fe/config.py` | Loads `config.yaml`, resolves output directories |
| `fe/io_video.py` | Opening videos, iterating frames, blur scoring |
| `fe/stabilize.py` | Shake removal (static-anchor tracking, bed template tracking) |
| `fe/segment.py` | The trained YOLO segmenter, with temporal jump rejection |
| `fe/calibrate.py` | Pixels → millimetres: homographies, bed quads, **the global scale model** |
| `fe/layers.py` | Height series and layer-step detection |
| `fe/defects.py` | Per-frame defect *signals* measured from masks and pixels |
| `fe/defect_events.py` | The **defect catalogue**, quality gating, and signal → event detection |
| `fe/sync.py` | Video time ↔ UTC ↔ IMU/GPS |
| `fe/plotstyle.py` | One visual language for every figure |
| `tests/` | 15 tests that pin the detector's sensitivity *and* its specificity |

---

## 3. The workflow, step by step

### Step 0 — Tell the program about your videos

Open `config.yaml` and list each recording:

```yaml
videos:
  - path: "/Users/prashidha/Desktop/New folder/3.54pm_video.MP4"
    start_time_utc: "2026-04-30 20:54:00"   # when the recording started
    bed_roi: [1560, 1500, 700, 140]         # optional, see §5
```

The **file name** becomes the output folder name and is what `--video` matches.

### Step 1 — Index the frames · `extract_frames.py`

Walks the video at `analysis_stride` (every 3rd frame ≈ 10 fps), scores each
frame's sharpness, and picks the sharpest frame in the first 30 seconds as
`reference.jpg` — the geometric anchor everything else is measured against.

**Check:** `reference.jpg` should be a sharp, clear view of the printer.

### Step 2 — Remove the camera shake · `stabilize.py`

The camera is bolted to the *truck*, not the printer, so every frame moves.
Nothing can be measured until that is undone.

The stage finds which pixels barely move (the printer's own frame) versus which
move a lot (the road outside, the sliding bed), tracks corners only in the
still region, and computes the transform that puts every frame back onto the
reference.

**Check this one properly — everything downstream depends on it:**

```bash
open output/3.54pm_video/debug_stab.mp4     # 30 s, raw next to stabilized
```

The console prints the percentage of frames stabilized and the median error. A
good run is **>95% at 1–2 px**. If the automatic still-region mask has grabbed
moving scenery, paint over it in `static_mask.png` (black = ignore) and re-run —
an existing file is always reused.

### Step 3 — Find the parts · `run_seg.py`

Runs the trained model on every analysed frame and records where the bed, the
nozzle tip, the printed object and the toolhead are. It saves a cut-out mask of
the object for each frame, and fits a quadrilateral to the bed.

**This is the slowest stage and the one to re-run after any retraining.**
Everything after it is stale until you do.

**Check:** the console prints a detection rate per class. The object should be
found in most frames.

### Step 4 — Convert to millimetres · `layers.py`

The bed is a known 256 mm square, and it is the only ruler in the system —
there is no depth sensor. From the bed's shape in the image the program works
out how many millimetres one pixel is worth at each height in the frame, then
converts the object's pixel height into real millimetres and detects where each
printed layer begins.

**Check:** the console prints the scale source; it should say
`pooled bed quads (global)`. Then look at `layers.png` — it should be a rising
staircase, not a noisy cloud.

> **Why "pooled" matters.** A single frame's view of the bed is often partly
> hidden by the toolhead, which makes the bed look half its real size and
> doubles the estimated scale. Before this was pooled across all frames, the
> program reported this part as **97.9 mm** tall. It is **29.0 mm**.

### Step 5 — Measure the defect signals · `defects.py`

Measures, per frame: top-edge roughness, side-wall wobble, stringing above the
part, and the nozzle gap. It does **not** decide what is a defect — that needs
the whole video for context.

Use `--no-video` to skip stringing (the only signal needing a video decode) and
finish in seconds.

### Step 6 — Read the answer · `defect_report.py`

Judges every signal, names each defect, timestamps it, and draws the report.

```bash
open output/3.54pm_video/defect_report.html
```

### Step 7 — Reconstruct the part · `reconstruct.py`

Measures the object's width at **every layer** by pooling every frame that had
already printed that height — thousands of measurements per layer — then builds
a solid from that profile.

```bash
.venv/bin/python scripts/reconstruct.py --video 3.54pm
.venv/bin/python scripts/reconstruct.py --video 3.54pm --depth axisymmetric
```

It prints its own accuracy: how well two independent halves of the frames agree
(repeatability), and how much the reconstruction overlaps the frames it came
from. See [§4](#4-how-to-read-the-outputs) for what the figures mean and
[§10](#10-project-status-and-known-limits) for what a single camera can and
cannot recover.

### Optional steps

- **`solidify.py`** — the earlier reconstruction. Superseded by stage 09 for
  accuracy (it assumes depth = width, which inflates a non-round part), but it
  keeps two useful modes: `--fresh` runs the model in memory straight from the
  video when the segmentation outputs are missing or stale, and `--offline`
  rebuilds from cached masks with no video at all.

### Re-training the model (only when you need to)

This is a separate, occasional workflow — you only touch it when adding a new
class or new footage, or when correcting labels to improve accuracy. The short
version:

```bash
# 1. auto-label a sample of frames (check the overlays first)
.venv/bin/python scripts/autolabel.py --pilot 40      # inspect output/autolabel_pilot/overlays/
.venv/bin/python scripts/autolabel.py                 # full run

# 2. correct the labels by hand in Roboflow, then export a YOLOv11 dataset

# 3. fine-tune
.venv/bin/python scripts/train_seg.py --data extractor.v1i.yolov11/data.yaml --epochs 100

# 4. point config.yaml at the new weights, VERIFY THE CLASS ORDER (see §5),
#    then re-run the pipeline for every video
.venv/bin/python scripts/run_all.py --from 05
```

The full, step-by-step version — extracting frames, uploading to Roboflow,
labelling, exporting the YOLO dataset, and training — is in
[§11](#11-training-the-segmentation-model-roboflow-workflow).

---

## 4. How to read the outputs

Open `output/<video>/defect_report.html`. It presents six things in order.
Every figure is also a standalone PNG, and all of them are collected in
`defect_report.pdf` for an appendix.

### The three numbers at the top

How many **critical**, **major** and **minor** defects were found.
Severity is *how far past its threshold* an event's worst moment got:

| Severity | Meaning |
|---|---|
| ■ critical | reached **2.5×** its threshold or more |
| ▲ major | reached **1.5×** to 2.5× |
| • minor | crossed the threshold, below 1.5× |

Severity is about **magnitude**, not duration — duration is a separate column.

### Figure 1 — "What was found" and "What could be seen"

The left panel counts occurrences per defect type. **The right panel is the one
that keeps you honest:** it shows how much of the print each defect could
actually be judged on.

> A grey bar means **"unknown"**, not **"clean"**. If the object was only
> trackable in 20% of frames, "no defects found" means almost nothing. Always
> read the left panel through the right one.

### Figure 2 — Timeline: when it happened

Three panels sharing one time axis:

- **top** — the object's height climbing through the print. *Gaps in this trace
  are moments the object could not be tracked at all.*
- **middle** — one lane per defect type; each coloured block is one event,
  positioned and sized by when it happened and how long it lasted.
- **bottom** — road vibration from the IMU (only when the sensor logs are
  present).

Lanes that say *"not measured"* had no usable signal — again, unknown, not clean.

### Figure 3 — The evidence behind every decision

One panel per defect type. Each plots **exactly the quantity the detector
compared against its threshold**, with the threshold drawn as a horizontal line
and each called event shaded.

This is what makes the report auditable rather than something you have to trust:
you can see for yourself why each event was or was not called, and whether a
threshold sits sensibly relative to the noise.

Panels labelled *z-score* are measured against a **local** baseline (±30 s), so
a slow drift over the print is not a defect — only being unlike the surrounding
minute is.

### Figure 4 — What it actually looked like

The real video frames at the worst moments, stabilized and cropped to the part,
each outlined in **cyan** with the segmentation the measurements came from.

**Use this to sanity-check everything else.** If the cyan outline does not hug
the object — if it has grabbed the toolhead or a piece of road — then the
numbers for that moment are meaningless, however confident the table looks.

### Table 5 — Every defect in order of severity

Video time, UTC time, duration, which printed layer it fell in, the peak value
against the threshold it had to beat, and the road conditions at that instant.

### Table 6 — What was checked, and how

Every defect in the catalogue, **including the ones that found nothing**, with
its threshold, whether that threshold is physical or relative, and the usual
physical cause. A ⚙ note means the threshold was **raised** because the
configured value was below what this recording's own measurement noise produces
— see [§6](#6-how-defect-detection-works).

### The reconstruction figures

**`reconstruction.png`** — four panels:

- **Width at every layer.** The measured profile. The shaded band is the middle
  50% of frames, so a wide band means that height is uncertain. This is the
  core measurement and it is genuinely accurate.
- **Evidence behind each layer.** How many frames measured each height. It
  falls off at the top, because the last layers exist in only the final frames
  — trust the top of the profile least.
- **Measured outline.** The consensus front-view silhouette that every
  dimension is derived from.
- **Repeatability check.** The profile rebuilt separately from odd- and
  even-numbered frames. Two independent halves of the data should land on top
  of each other; the gap between them is the measurement's own noise.

**`reconstruction_check.png`** — the reconstructed outline drawn back onto real
frames in cyan, with the percentage overlap. **This is the figure to look at
first.** If the cyan outline hugs the part, the reconstruction is faithful; if
it drifts off, nothing downstream is trustworthy.

Note what this does *not* test: the overlap is measured against the silhouette,
so it scores the **front view only**. Both depth models produce exactly the same
94.5%. A silhouette cannot check depth, and no figure built from these
recordings can.

**`reconstruction_3d.png`** — three views of the solid, with W × D × H in the
title. `reconstruction.ply` / `.obj` open in any 3D viewer.

**`reconstruction.xlsx`** — a *Layers* sheet with width, depth, cross-section
area, and running volume for every layer, and a *Summary* sheet with the
headline numbers.

> **Width is measured; depth is assumed.** One fixed camera 11.5° above the bed
> never sees the part from the side, so its front-to-back extent cannot be
> recovered. The `planar` model (default) gives every layer the same depth,
> taken from the tube diameter measured at the top of the part — right for a
> part that bends in the image plane, such as this elbow. `--depth axisymmetric`
> sets depth = width instead, which is right for a cylinder or vase. The stage
> prints the volume under **both**, so the cost of the assumption is visible.
> On `3.54pm_video` they differ by 1.5×.

### The other figures

| File | What it tells you |
|---|---|
| `layers.png` | Height over time as a staircase, with detected layer steps. Should climb steadily. |
| `nozzle_gap.png` | Apparent nozzle-to-part gap over time. |
| `reconstruction.png` | **The part's measured shape** — see below. |
| `reconstruction_3d.png` | Three views of the reconstructed solid, dimensions in the title. |
| `reconstruction_check.png` | The reconstruction drawn back onto real frames, with the overlap score. |
| `solid_approx.png` | The older stage-12 solid, for comparison. |
| `debug_stab.mp4` | Raw next to stabilized — your check that shake removal worked. |
| `motion_heatmap.jpg` | What the stabilizer considered still (blue) versus moving (red). |


---

## 5. Configuration

Everything is driven from `config.yaml`.

| Block | Key | What it controls |
|---|---|---|
| `videos[]` | `path` | The MP4. Its filename becomes the output folder and the `--video` match. |
| | `start_time_utc` | When the recording started. Anchors every timestamp. Refined automatically by IMU cross-correlation when the logs exist. |
| | `bed_roi` | `[x, y, w, h]` of a distinctive patch on the bed front, for bed-motion tracking. Optional. |
| `output_dir`, `models_dir` | | Where results and weights go. |
| `frames` | `analysis_stride: 3` | Process every 3rd frame. **The main speed/quality dial** — 6 halves the work. |
| | `label_stride: 90` | How often to save a frame for labelling. |
| | `blur_drop_quantile: 0.10` | The blurriest 10% of frames are excluded from measurement. |
| `stabilize` | `reref_every: 100` | Re-anchor tracking every ~10 s so it never drifts across minutes. |
| | `max_corners`, `corner_quality`, `ransac_thresh_px` | Tracking sensitivity. Loosen if stabilization is poor on low-texture footage. |
| `printer` | `bed_size_mm: 256.0` | **The ruler for the entire project.** Verify it with a real ruler — every millimetre reported scales with this number. |
| | `layer_height_mm: 0.2` | Slicer layer height; converts height steps into layer numbers. |
| `classes` | | **Must match the trained model's class order exactly** — see the warning below. |
| `segmentation` | `weights` | Path to `best.pt`. Set after training. |
| | `conf: 0.30`, `imgsz: 1280` | Detection confidence floor and inference resolution. |
| | `max_jump_px: 80` | Reject detections that jump more than this between frames. |
| `defects` | `layer_shift_mm: 0.5` | Layer-shift threshold — raised automatically if below the noise floor. |
| | `roughness_highpass_px`, `stringing_band_px` | Measurement window sizes. |
| `nozzle_gap` | `event_gap_mm: 1.5` | Gap size that counts as a defect. |
| `timeline` | `resample_hz: 1.0` | Resolution of the fused table. |
| `sensors` | `gpx_path`, `mcap_path`, `app_dir` | GPS and IMU logs. Missing logs degrade gracefully. |

> ### 🔴 The class-order trap — check this after every retrain
>
> The program names each detection by **its position in the `classes` list**,
> not by the name stored in the weights file. The trained model emits:
>
> ```
> bed, nozzle_tip, printed_object, toolhead
> ```
>
> Confirm with:
>
> ```bash
> .venv/bin/python -c "from ultralytics import YOLO; \
> print(YOLO('models/yolo11s-seg-print/weights/best.pt').names)"
> ```
>
> If `config.yaml` lists them in a different order, **every measurement is
> silently taken on the wrong object** — an earlier version had `toolhead` and
> `printed_object` swapped, so every saved "object" mask was actually the
> toolhead. `solidify.py` refuses to run on such data, but no other stage
> checks.

---

## 6. How defect detection works

All of this lives in `fe/defect_events.py`. **Every rule below exists because
the naive version produced a false positive on real footage.** The first run of
this detector on `3.54pm_video` reported **51 defects, including 5 "critical
layer shifts", on a print that succeeded.** It now reports 8, and that is the
honest number.

### The catalogue

Defects are declared as data, not code — a list of `DefectSpec`:

| Defect | Measured from | Threshold | Reads as |
|---|---|---|---|
| `height_collapse` | height below its achieved maximum | 3 × layer height, **absolute** | the part detached or was knocked over |
| `layer_shift` | sideways step of the base between layers | `layer_shift_mm`, **absolute** | a jolt made the belt skip; layers above print offset |
| `print_stall` | time since the object last grew | 4 × the measured layer cadence | extrusion failed |
| `nozzle_gap` | gap above the part | `event_gap_mm`, **absolute** | nozzle not laying material |
| `over_extrusion` | fill ratio of the outline | z ≥ 3.5, **relative** | a blob; the object bulged out of its outline |
| `under_extrusion` | fill ratio of the outline | z ≤ −3.5, **relative** | a bite missing from the outline |
| `edge_wobble` | waviness of the side walls | z ≥ 3.0, **relative** | vibration ringing — expected to track road roughness |
| `rough_surface` | raggedness of the top edge | z ≥ 3.0, **relative** | material disturbed before it set |
| `stringing` | edge density just above the part | z ≥ 3.0, **relative** | oozed strands |

**Absolute** thresholds are physical — 0.5 mm is 0.5 mm on any printer.
**Relative** ones are z-scores, because there is no universal scale for
"too rough"; they only mean "unlike the rest of this print".

### The five rules that make it trustworthy

1. **Only judge frames where the object was actually tracked.** The segmenter
   sometimes locks onto something else: the base jumps hundreds of pixels and
   the width doubles. The part is bolted in place, so anything far from the
   video's own median position or width is a tracking failure, not a defect.

2. **Require local support.** A lone good frame inside a stretch where the
   segmenter kept losing the object is not evidence — those frames are partial
   masks that measure short *and* narrow, and they were the single biggest
   source of fake "under-extrusion". At least half of a frame's ±2 s
   neighbourhood must also be tracked.

3. **Use scale-invariant shape, not raw size.** A mask drawn a few percent tight
   shrinks height, width and area *together* and looks exactly like
   under-extrusion. The **fill ratio** — area ÷ (height × width) — ignores that
   uniform scaling and reacts only to genuine shape change. On this footage it
   cut the anomaly rate from 3.0% of frames to 0.2%.

4. **Compare against a local baseline, not the whole video.** Signals drift for
   innocent reasons: as the object grows, the strip of image the stringing
   metric looks at sweeps upward across a changing outdoor background, and
   `stringing` rose steadily from 0.059 to 0.102 across the print. A global
   z-score turned that drift into a cluster of "defects" in the final 50
   seconds. A ±30 s baseline removes it.

5. **Demand persistence, and respect the noise floor.**
   - Every defect has a minimum duration; single-frame excursions are noise.
     `height_collapse` requires **10 seconds**, because a real collapse never
     recovers — a dip that comes back is the mask briefly losing the top.
   - Any configured threshold sitting below this recording's own measurement
     scatter is **raised, and the report says so**. On `3.54pm_video` the 0.5 mm
     layer-shift threshold becomes 4.6 mm, because per-layer centroid noise
     reaches that on its own. Reporting a defect the data cannot resolve is
     worse than reporting none.

One more trap, fixed and worth not reintroducing: the "achieved height" must not
be a plain running maximum. One tall outlier frame permanently inflates it,
after which every later frame reads as a collapse and nothing ever beats the
spike again — which also manufactured a 136-second "print stall". It is a
trailing upper quartile, so a value must persist before it counts.

### Tests

```bash
.venv/bin/python tests/test_defect_events.py      # or: python -m pytest tests/ -q
```

15 tests build a synthetic print and inject one thing each. Half prove
**sensitivity** — an injected collapse, layer shift, blob, notch, wobble burst
and stall are all found. Half prove **specificity** — a one-frame glitch, a slow
drift, a tracking dropout, a uniformly tight mask and a lone tall outlier are
all correctly ignored.

**Run them after any change to `fe/defect_events.py`.** The two properties pull
against each other, and it is very easy to remove a false positive by
accidentally suppressing everything.

---

## 7. Every output file

All results land in `output/<video_name>/`. This folder is gitignored.

### The report

| File | What it is |
|---|---|
| `defect_report.html` | **Open this.** Everything, in reading order. |
| `defect_report.pdf` | The same figures, print/appendix ready. |
| `defect_overview.png` | Figure 1 — counts and measurability. |
| `defect_timeline.png` | Figure 2 — when each defect happened. |
| `defect_signals.png` | Figure 3 — every signal against its threshold. |
| `defect_frames.png` | Figure 4 — the real frames at the worst moments. |
| `defect_report.xlsx` | Numeric record: Events / Summary / Signals sheets. |

### Measurements

| File | Stage | Contents |
|---|---|---|
| `frames.parquet` | 01 | Per-frame time and blur score |
| `video_meta.parquet` | 01 | fps, resolution, frame count, reference frame |
| `reference.jpg` | 01 | The geometric anchor frame |
| `static_mask.png` | 02 | Which pixels count as still — **hand-editable** |
| `motion_heatmap.jpg` | 02 | Visual of the motion map |
| `stabilization.parquet` | 02 | Per-frame shake transform and its quality |
| `debug_stab.mp4` | 02 | Raw vs stabilized, 30 s |
| `segmentation.parquet` | 05 | Per-frame boxes, confidences, areas, bed corners |
| `masks/obj_*.png` | 05 | Cut-out mask of the object per frame |
| `nozzle_gap.parquet` / `.png` | 07 | Apparent nozzle-to-part gap |
| `heights.parquet` | 08 | Per-frame height, width, and scale in mm |
| `layers.parquet` / `layers.png` | 08 | Detected layer steps |
| `defect_signals.parquet` | 10 | Every per-frame defect signal |
| `solid_approx.ply/.obj/.png` | 12 | The reconstructed 3D solid (millimetres) |
| `solid_silhouette.png`, `heightmap.png/.npy` | 12 | Silhouette and top-down height map |
| `reconstruction.png` / `_check.png` / `_3d.png` | 09 | **The reconstructed part**: profile, accuracy check, 3D views |
| `reconstruction.ply` / `.obj` / `.xlsx` | 09 | The solid in mm, and per-layer width/depth/area/volume |

The program writes **no CSV files** — tabular data is in `.parquet` (for code)
and `.xlsx` (for people), and everything meant for reading is a figure.

---

## 8. Extending the program

**Add a video.** Append it to `videos:` in `config.yaml`, then
`run_all.py --video <name>`. It does not need to be in the training set.

**Add a new defect.** Append a `DefectSpec` to `CATALOG` in
`fe/defect_events.py` and make sure the signal it names exists — either measure
it per frame (`fe/defects.py` + `scripts/defects.py`) or derive it in
`derive_signals`. The report, all four figures, the summary and the Excel export
all iterate the catalogue, so nothing else changes. Then add one sensitivity and
one specificity test to `tests/test_defect_events.py`.

**Add a measurement stage.** Put the algorithm in a new `fe/` module and the CLI
in `scripts/`, following the shape of any existing stage (argparse → `load_config`
→ loop videos → `video_output_dir` → read parquet → write parquet → print a
`[NN]` summary). Register it in `PIPELINE` in `run_all.py` with its inputs and
outputs so staleness tracking works.

**Make it faster.** Raise `frames.analysis_stride`, or lower
`segmentation.imgsz` from 1280 (small objects like the nozzle tip suffer first).

**Improve accuracy**, in order of impact:
1. Train longer — the current weights saw only ~12 epochs.
2. Add corrected labels for `nozzle_tip`, which is currently barely detected.
3. Verify `bed_size_mm` with a physical ruler.

**Run on NVIDIA or CPU.** Two places hard-code `device="mps"`:
`fe/segment.py` and `scripts/train_seg.py`. `fe/autolabel.py` already has a
`pick_device()` helper that probes mps → cuda → cpu; reuse it rather than
writing new logic.

---

## 9. Troubleshooting

| Symptom | What it means and what to do |
|---|---|
| `segmentation.weights not set` | Run stage 04, then paste the printed `best.pt` path into `config.yaml`. |
| `Only N corners found in static mask` | The still-region mask is too small or featureless. Delete `static_mask.png` to rebuild it, or paint a better one. |
| Low stabilized-frame %, large residual | Watch `debug_stab.mp4`. Usually the mask caught moving scenery — edit `static_mask.png`. |
| Object measurements look 2–3× too large | Scale. Stage 08 should print `pooled bed quads (global)`; if it says per-frame quads, the bed is being detected too rarely. |
| `solidify.py` refuses to run, citing class order | It caught a stale file from before the class-order fix. Correct `classes` in `config.yaml` and re-run from stage 05. |
| Report says **"not judged — too little data"** | That signal was measurable in under 35% of frames. For `nozzle_gap` this means the nozzle tip is rarely detected — retraining that class is the fix. |
| A threshold was **raised** (⚙ in the report) | The configured value was below this recording's measurement noise. Improve the segmentation to lower the noise floor; do not simply force the threshold back down. |
| Defect counts look implausibly high | Check the tracked-frame percentage first. Detection dropouts, not print defects, are the usual cause — see [§6](#6-how-defect-detection-works) rules 1–2. |
| Figure 4 outlines do not hug the object | The segmentation is wrong for those frames; treat their measurements as unreliable and retrain. |
| `--video 2pm` also processed `3.42pm_video` | Plain substring matching. Use a longer, unambiguous fragment. |
| IMU/GPS columns are missing | The sensor logs are not where `config.yaml` points. See [§10](#10-project-status-and-known-limits). |

---

## 10. Project status and known limits

### What is current

**`3.54pm_video` is fully processed and current** — every stage has been run
against the corrected class order and the pooled scale model. Its report is the
reference example. Verified numbers for this recording:

- reconstruction: **28.8 mm tall, 27.6 mm at its widest**, tube diameter
  **16.4 mm**, watertight solid **29.0 × 16.6 × 28.8 mm**, solid hull **9.0 cm³**
- reconstruction repeatability: two independent halves of the frames agree to
  **0.04 mm** on average (0.20 mm at p95), and the reconstruction overlaps the
  observed frames by **94.5%** (median, n=400)
- object tracked in **69%** of analysed frames
- **8 defects**: 7 minor edge-wobble events and 1 minor print stall — consistent
  with a print that visibly succeeded

The other five videos still have segmentation from **before** the class-order
fix, so everything downstream of stage 05 is stale for them. Bring one up to
date with:

```bash
.venv/bin/python scripts/run_all.py --video 3.13pm --from 05
```


### Measurement limits on the current footage

These are measured, not assumed, and they bound what any conclusion can claim:

- **Layer shift below ~4.6 mm is not resolvable.** Per-layer base-centroid noise
  reaches that on its own. Better segmentation would lower it; a lower threshold
  would only report noise.
- **Nozzle gap is not measurable at all** on `3.54pm_video` — the nozzle tip is
  detected in 0% of frames, so the stage falls back to the toolhead box, which
  sits tens of millimetres above the real tip. Gap defects are disabled rather
  than reported wrongly. **Retraining `nozzle_tip` is the single highest-value
  model improvement.**
- **Depth cannot be measured at all.** The camera is fixed roughly 11.5° above
  the bed plane, so it never sees the part from the side or above. The bed
  slings the part toward and away from the camera, but that is a pure
  translation along the viewing direction and reveals no new shape. Width and
  height are measured; depth is a stated model, and stage 09 reports the volume
  under both models (they differ by 1.5× here). Recovering depth for real would
  need a second camera, or a mirror placed to give a side view.
- **Internal voids are invisible.** A silhouette cannot see the elbow's bore, so
  the reported volume is the **solid hull**, not the plastic actually extruded.
- **The very bottom 1–2 mm is unreliable** — the base meets the bed, and shadow
  and contact make the mask boundary ambiguous there. The profile figure shows
  this honestly as a wide uncertainty band at z ≈ 0.
- **Roughly 31% of frames are not usable** for measurement (blur, tracking
  dropout, occlusion). Coverage is reported per defect in Figure 1 for exactly
  this reason.

### About the recordings

| Video | Content |
|---|---|
| `3.54pm_video` | **Best view — start here.** Fully processed. |
| `2.14pm_video`, `3.13pm_video` | Reach the finished part |
| `2pm_video`, `3pm_video`, `3.42pm_video` | Mid-print partials |
| `2.14pm_video` | Far and side-on; bed detection fails in the last ~11 s |

---

## 11. Training the segmentation model (Roboflow workflow)

Everything in the pipeline downstream of stage 05 rests on one thing: a YOLO
segmentation model that reliably finds the **bed**, **nozzle_tip**,
**printed_object** and **toolhead**. This section is the end-to-end recipe for
producing that model — from raw video to a `best.pt` you can point `config.yaml`
at. You do this **only** when you add a new class, add new footage, or want to
raise accuracy by correcting labels.

The path is: **extract frames → (optionally auto-label) → upload to Roboflow →
label / correct → export a YOLOv11 dataset → train → verify → deploy.**

> 🔴 **The class order is the whole game.** Roboflow assigns class indices
> **alphabetically** by default, which happens to match this project's order —
> `bed, nozzle_tip, printed_object, toolhead`. If you rename classes, reorder
> them, or add one, that alphabetical order can shift, and then every downstream
> measurement is silently taken on the wrong object (see [§5](#5-configuration)).
> Check the exported `data.yaml` `names:` list against `config.yaml` before you
> train, and check the trained weights again after. This is not optional.

### Step 1 — Get the training frames

Stage 01 already does this for you. Every time you run `extract_frames.py` (or
`run_all.py`) on a video, it saves one frame every `label_stride` frames (90 by
default, ~4 s apart) into a labelling pool:

```
output/<video_name>/label_pool/<video_name>_000090.jpg
                                <video_name>_000180.jpg
                                ...
```

So to gather frames for training, just make sure each video has been extracted:

```bash
.venv/bin/python scripts/run_all.py --only 01          # every configured video
# or a single one:
.venv/bin/python scripts/extract_frames.py --video 3.54pm
```

Each `label_pool/` holds ~150 frames per video. These are full-resolution,
already sharpness-filtered (the blurriest are dropped), and drawn from across
the whole print — exactly what you want in a training set. Pull frames from
**several** videos, not one, so the model sees the object at different heights,
lighting and camera distances.

**Tune the count** with `frames.label_stride` in `config.yaml`: lower it to save
more frames (denser sampling), raise it for fewer. A few hundred labelled frames
total is plenty for this four-class problem.

### Step 2 (optional) — Pre-label automatically to save annotation time

`autolabel.py` uses a text prompt → box → SAM-mask pipeline to produce a first
draft of the labels, so you correct instead of drawing from scratch. Always run
the pilot first and eyeball the overlays before committing:

```bash
.venv/bin/python scripts/autolabel.py --pilot 40    # writes output/autolabel_pilot/overlays/
# inspect the overlays; if they look reasonable:
.venv/bin/python scripts/autolabel.py               # full run
```

This is a convenience, not a requirement — you can skip straight to Roboflow and
label by hand. `nozzle_tip` in particular is small and auto-labels poorly, so
expect to draw most of those yourself.

### Step 3 — Create a Roboflow project and upload the frames

1. At [roboflow.com](https://roboflow.com), create a new project. Set the
   project type to **Instance Segmentation** (not object detection — the
   pipeline needs masks, not just boxes).
2. Define the four classes **exactly** as named here, all lowercase:
   `bed`, `nozzle_tip`, `printed_object`, `toolhead`.
3. **Upload** the JPGs from the `label_pool/` folders. Drag the folders in, or
   point Roboflow's uploader at them. If you auto-labelled in Step 2, upload the
   generated annotations alongside the images so they import as a starting draft.

### Step 4 — Label (or correct) every frame

For each image, draw or fix a **polygon mask** per visible object:

- **bed** — the print bed / build plate surface.
- **nozzle_tip** — just the metal tip where filament exits. Small; the most
  valuable and most under-labelled class. Extra care here directly unlocks the
  nozzle-gap measurement (currently disabled because this class is barely
  detected — see [§10](#10-project-status-and-known-limits)).
- **printed_object** — the part being printed, and only the part.
- **toolhead** — the moving print head assembly. Keep it distinct from the
  object; confusing the two is the exact mistake that caused the historical
  class-swap bug.

Tighten masks so they hug the real boundary — a mask drawn a few percent loose
or tight becomes measurement error later. Not every class appears in every
frame; label only what is visible.

### Step 5 — Generate a version and export as YOLOv11

1. In Roboflow, add a **train/valid/test split** (e.g. 70/20/10).
2. **Preprocessing:** resize to match the training resolution or leave at source
   — training runs at `segmentation.imgsz` (1280) regardless.
3. **Augmentation:** keep it minimal and geometry-preserving. The camera is
   fixed and gravity is real, so **do not** add vertical flips or large
   rotations — a bed above a nozzle is not a valid scene. `train_seg.py` already
   applies light, plausible augmentation (±3° rotation, small scale/translate,
   **no** horizontal flip), so heavy Roboflow augmentation only fights it.
4. **Generate** the version, then **Export → Format: YOLOv11 → download zip**
   (or use the `Download Dataset` code snippet).
5. Unzip it into the project root. You get the structure this repo already
   ships as `extractor.v1i.yolov11/`:

   ```
   extractor.v1i.yolov11/
     data.yaml            # nc: 4, names: [bed, nozzle_tip, printed_object, toolhead]
     train/images  train/labels
     valid/images  valid/labels
     test/images   test/labels
   ```

6. **Open `data.yaml` and confirm the `names:` order** matches `config.yaml`'s
   `classes:` block, in the same order. This is the checkpoint that prevents the
   class-order trap.

### Step 6 — Fine-tune

```bash
.venv/bin/python scripts/train_seg.py \
    --data extractor.v1i.yolov11/data.yaml \
    --epochs 100
```

What `train_seg.py` does (see `scripts/train_seg.py`): starts from
`yolo11s-seg.pt`, trains on Apple `mps` at `imgsz` 1280 with `batch: 4`,
`patience: 25` early stopping, and the conservative augmentation above. Weights
land in `models/yolo11s-seg-print/weights/`, and it prints the exact
`best.pt` path to paste into `config.yaml`. Training takes **hours** on the
laptop GPU.

- **Resume** an interrupted run: `train_seg.py --resume` (reads
  `models/yolo11s-seg-print/weights/last.pt`; data/epochs/imgsz come from the
  checkpoint).
- **Run on NVIDIA/CPU:** the `device="mps"` in `train_seg.py` is hard-coded —
  change it, or reuse the `pick_device()` helper from `fe/autolabel.py`
  (see [§8](#8-extending-the-program)).
- **More epochs help.** The shipped weights saw only ~12 epochs; that is the
  single biggest accuracy lever ([§8](#8-extending-the-program)).

### Step 7 — Verify the class order, then deploy

Before trusting a single measurement, confirm the weights emit classes in the
order `config.yaml` expects:

```bash
.venv/bin/python -c "from ultralytics import YOLO; \
print(YOLO('models/yolo11s-seg-print/weights/best.pt').names)"
# expect: {0: 'bed', 1: 'nozzle_tip', 2: 'printed_object', 3: 'toolhead'}
```

If that order matches `classes:` in `config.yaml`, set the weights path and
re-run the pipeline from segmentation onward (everything below stage 05 is stale
until you do):

```yaml
segmentation:
  weights: "/Users/prashidha/Desktop/Road test/extractor/models/yolo11s-seg-print/weights/best.pt"
```

```bash
.venv/bin/python scripts/run_all.py --from 05          # every video
# or one at a time:
.venv/bin/python scripts/run_all.py --video 3.54pm --from 05
```

Then check `defect_frames.png` / `reconstruction_check.png` for the video: if
the cyan outline hugs the part, the new model is doing its job. If it grabs the
toolhead or the road, add more corrected labels for the frames it fails on and
train again.
