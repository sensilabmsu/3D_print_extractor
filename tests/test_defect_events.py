"""Tests for the defect detector.

Two things need proving, and they pull in opposite directions:

  * **Sensitivity** — when a real defect is present, it is found. Most of the
    work in this detector was suppressing false positives, and it would be
    easy to suppress everything.
  * **Specificity** — the known artifacts of this rig (a one-frame mask
    glitch, the segmenter losing the object, a slow drift in the background)
    do NOT become defects.

Every test builds a synthetic print, injects one thing, and asserts what the
detector should say about it.

Run with:  .venv/bin/python -m pytest tests/ -q
      or:  .venv/bin/python tests/test_defect_events.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.defect_events import (adaptive_thresholds, derive_signals, detect_all,
                              gate_quality)

FPS = 10.0          # effective analysis frame rate (30 fps / stride 3)
LAYER_MM = 0.2
CFG = {"printer": {"layer_height_mm": LAYER_MM, "bed_size_mm": 256.0},
       "defects": {"layer_shift_mm": 0.5}, "nozzle_gap": {"event_gap_mm": 1.5}}


def make_print(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """A clean print: grows steadily, well tracked, mild measurement noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FPS
    height = 10.0 + 0.02 * t                       # ~0.02 mm/s of growth
    width = np.full(n, 29.0)
    df = pd.DataFrame({
        "frame_idx": np.arange(n) * 3,
        "t_video_s": t,
        "is_blurry": False,
        "object_conf": 0.92,
        "mm_per_px": 0.1556,
        "centroid_x_px": 1730.0 + rng.normal(0, 3, n),
        "height_mm": height + rng.normal(0, 0.25, n),
        "width_mm": width + rng.normal(0, 0.25, n),
        "roughness_px": 1.10 + rng.normal(0, 0.10, n),
        "wobble_px": 1.40 + rng.normal(0, 0.12, n),
        "stringing": 0.070 + rng.normal(0, 0.004, n),
    })
    # area consistent with a ~0.89 fill of the bounding box
    fill = 0.89 + rng.normal(0, 0.006, n)
    df["area_px"] = fill * df.height_mm * df.width_mm / df.mm_per_px ** 2
    df["layer_idx"] = np.floor(height / LAYER_MM).astype(int)
    return df


def run(df: pd.DataFrame) -> pd.DataFrame:
    sig = derive_signals(df, LAYER_MM)
    thresholds, _ = adaptive_thresholds(sig, CFG)
    return detect_all(sig, thresholds)


def kinds(events: pd.DataFrame) -> set:
    return set() if events.empty else set(events["defect"])


# ----------------------------------------------------------- specificity

def test_clean_print_has_no_defects():
    assert kinds(run(make_print())) == set(), "a clean print must report nothing"


def test_single_frame_glitch_is_not_a_defect():
    """One bad mask is noise; the minimum-duration rule must absorb it."""
    df = make_print()
    df.loc[1500, ["height_mm", "width_mm", "area_px"]] = [4.0, 12.0, 3e5]
    assert kinds(run(df)) == set()


def test_slow_background_drift_is_not_a_defect():
    """Signals drift as the object grows and the scene changes behind it.
    The local baseline must absorb that instead of flagging the video's end."""
    df = make_print()
    df["stringing"] += np.linspace(0, 0.06, len(df))    # doubles over the print
    df["roughness_px"] += np.linspace(0, 1.0, len(df))
    assert kinds(run(df)) == set()


def test_tracking_dropout_is_not_under_extrusion():
    """The segmenter loses the object for a while and the few masks it does
    return are uniformly small. That is a dropout, not thin extrusion."""
    df = make_print()
    lost = slice(1200, 1500)
    df.loc[lost, "object_conf"] = np.nan                      # mostly no object
    survivors = np.arange(1200, 1500, 17)                     # sparse partials
    df.loc[survivors, "object_conf"] = 0.9
    df.loc[survivors, "height_mm"] *= 0.92                    # uniformly small
    df.loc[survivors, "width_mm"] *= 0.92
    df.loc[survivors, "area_px"] *= 0.92 ** 2
    assert "under_extrusion" not in kinds(run(df))


def test_uniformly_small_mask_is_not_extrusion():
    """A mask drawn a few percent tight shrinks height, width and area
    together. The fill ratio is scale-invariant, so it must not react."""
    df = make_print()
    hit = slice(1000, 1100)
    for col, factor in (("height_mm", 0.93), ("width_mm", 0.93),
                        ("area_px", 0.93 ** 2)):
        df.loc[hit, col] *= factor
    assert kinds(run(df)) & {"under_extrusion", "over_extrusion"} == set()


def test_lone_outlier_cannot_fake_a_collapse():
    """One tall frame must not define the achieved height and make every
    later frame look like a collapse."""
    df = make_print()
    df.loc[600, "height_mm"] += 12.0
    assert "height_collapse" not in kinds(run(df))


# ----------------------------------------------------------- sensitivity

def test_detects_height_collapse():
    """The part comes off the bed at t=200s and never comes back."""
    df = make_print()
    df.loc[2000:, "height_mm"] -= 8.0
    events = run(df)
    assert "height_collapse" in kinds(events)
    hit = events[events.defect == "height_collapse"].iloc[0]
    assert 195 <= hit.start_t_video_s <= 240, hit.start_t_video_s


def test_detects_layer_shift():
    """Everything above layer 25 prints 3 mm to the right."""
    df = make_print()
    shifted = df.layer_idx >= df.layer_idx.min() + 25
    df.loc[shifted, "centroid_x_px"] += 3.0 / 0.1556        # 3 mm in pixels
    events = run(df)
    assert "layer_shift" in kinds(events)


def test_detects_under_extrusion():
    """A genuine notch: material missing from the outline, so the object
    fills less of its own box while staying the same size."""
    df = make_print()
    hit = slice(1500, 1560)                                  # 6 seconds
    df.loc[hit, "area_px"] *= 0.90                           # area only
    events = run(df)
    assert "under_extrusion" in kinds(events)


def test_detects_over_extrusion():
    df = make_print()
    df.loc[1500:1560, "area_px"] *= 1.10
    assert "over_extrusion" in kinds(run(df))


def test_detects_edge_wobble_burst():
    """A rough patch of road makes the walls ripple for four seconds."""
    df = make_print()
    df.loc[2200:2240, "wobble_px"] *= 2.5
    assert "edge_wobble" in kinds(run(df))


def test_detects_print_stall():
    """Extrusion fails: the object stops growing for two minutes."""
    df = make_print()
    frozen = df.loc[1000, "height_mm"]
    df.loc[1000:2200, "height_mm"] = frozen + np.random.default_rng(1).normal(
        0, 0.25, 1201)
    assert "print_stall" in kinds(run(df))


def test_severity_scales_with_magnitude():
    """A bigger excursion must not report as less severe than a small one."""
    rank = {"minor": 0, "major": 1, "critical": 2}
    sev = []
    for factor in (2.0, 6.0):
        df = make_print()
        df.loc[2200:2260, "wobble_px"] *= factor
        ev = run(df)
        ev = ev[ev.defect == "edge_wobble"]
        sev.append(rank[ev.iloc[0].severity] if not ev.empty else -1)
    assert sev[1] >= sev[0], sev


# ----------------------------------------------------------- the gate

def test_gate_rejects_position_jumps_and_keeps_good_frames():
    df = make_print()
    df.loc[800:820, "centroid_x_px"] += 900          # detector jumped away
    ok = gate_quality(df)
    assert not ok.loc[805], "a 900 px jump must be rejected"
    assert ok.loc[400], "an ordinary frame must be kept"
    assert ok.mean() > 0.90, "the gate must not throw away a clean print"


def test_gate_rejects_isolated_frames_inside_a_dropout():
    df = make_print()
    df.loc[1000:1400, "object_conf"] = np.nan
    df.loc[1200, "object_conf"] = 0.95               # lone survivor
    ok = gate_quality(df)
    assert not ok.loc[1200], "an isolated frame in a dropout has no support"


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {name}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
