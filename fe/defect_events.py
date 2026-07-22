"""Turning continuous per-frame signals into named defects with timestamps.

Every measurement stage in this project emits a *signal* — a number per frame.
A signal is not a defect. "Roughness was 4.2 px at frame 8130" is not something
anyone can act on; "the top surface went rough for 6 seconds starting at
20:57:03, while the truck was on washboard" is.

This module does that conversion, in three steps:

  1. **Normalize.** Some signals have a physical threshold (a 0.5 mm layer
     shift is a layer shift on any printer). Others — stringing, roughness —
     only have meaning relative to how this particular print usually looks, so
     they are converted to a robust z-score (median/MAD, which outliers cannot
     drag around the way mean/std can).
  2. **Threshold with hysteresis and a minimum duration.** A signal that
     crosses once for one frame is noise. An event must cross the threshold,
     stay above 70% of it, and last a minimum time. Nearby events merge.
  3. **Rank.** Severity is how far past its threshold the event's peak got,
     bucketed into minor / major / critical.

The catalogue below is the list of defects the system knows about. Adding a
new one is a matter of appending a DefectSpec and making sure the signal it
names exists in the per-frame table — no other code changes.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

HYSTERESIS = 0.70        # an open event stays open down to 70% of threshold
MIN_LAYER_FRAMES = 20    # fewest frames for a per-layer median to be trusted
ACHIEVED_WINDOW = 151    # trailing frames the "achieved height" is drawn from
ACHIEVED_MIN = 30        # fewest frames before an achieved height is claimed
SUPPORT_WINDOW = 41      # neighbourhood used to judge tracking stability
SUPPORT_MIN = 0.50       # at least half the neighbourhood must track too
LOCAL_WINDOW = 601       # frames (~60 s) a relative signal is judged against
MINOR, MAJOR, CRITICAL = "minor", "major", "critical"


@dataclass(frozen=True)
class DefectSpec:
    """One kind of print defect and how to recognise it in a signal."""
    key: str                 # machine name, e.g. "layer_shift"
    label: str               # human name, e.g. "Layer shift"
    signal: str              # column in the per-frame signal table
    threshold: float         # exceedance level (see threshold_kind)
    threshold_kind: str      # "absolute" (physical units) or "relative" (robust z)
    units: str               # units of the raw signal
    direction: str           # "high" | "low" | "abs" — which way is bad
    min_duration_s: float    # shorter excursions are noise
    merge_gap_s: float       # events closer than this are one event
    means: str               # what it means, in one line
    cause: str               # the usual physical cause


# Order matters only for presentation: worst-consequence defects first.
CATALOG: tuple[DefectSpec, ...] = (
    DefectSpec(
        key="height_collapse", label="Height collapse",
        signal="height_drop_mm", threshold=0.6, threshold_kind="absolute",
        # A real collapse never recovers: the part is off the bed and stays
        # off. A dip that comes back is the mask briefly losing the object's
        # top, so the minimum duration here is long on purpose.
        units="mm", direction="high", min_duration_s=10.0, merge_gap_s=5.0,
        means="The object suddenly got shorter than it had already been.",
        cause="The part detached from the bed or was knocked over — the "
              "failure mode a moving vehicle is most likely to cause.",
    ),
    DefectSpec(
        key="layer_shift", label="Layer shift",
        signal="layer_step_mm", threshold=0.5, threshold_kind="absolute",
        units="mm", direction="high", min_duration_s=1.0, merge_gap_s=2.0,
        means="The object's base moved sideways relative to where it had been.",
        cause="A jolt made the belt skip steps, or slid the plate — every "
              "layer above prints offset from the ones below.",
    ),
    DefectSpec(
        key="print_stall", label="Print stall",
        signal="stall_s", threshold=20.0, threshold_kind="absolute",
        units="s", direction="high", min_duration_s=5.0, merge_gap_s=10.0,
        means="The object stopped getting taller while printing continued.",
        cause="Extrusion failure — clog, filament grind, or the part no "
              "longer under the nozzle.",
    ),
    DefectSpec(
        key="nozzle_gap", label="Nozzle gap",
        signal="gap_mm", threshold=1.5, threshold_kind="absolute",
        units="mm", direction="high", min_duration_s=0.5, merge_gap_s=2.0,
        means="A visible gap opened between the nozzle and the top surface.",
        cause="The nozzle is not laying material where it should — "
              "under-extrusion, or the part sagging away from the tip.",
    ),
    DefectSpec(
        key="over_extrusion", label="Over-extrusion / blob",
        signal="fill_ratio", threshold=3.5, threshold_kind="relative",
        units="z", direction="high", min_duration_s=1.0, merge_gap_s=2.0,
        means="The object bulged out of its own outline.",
        cause="A blob of excess material, often deposited when motion "
              "stalled but extrusion did not.",
    ),
    DefectSpec(
        key="under_extrusion", label="Under-extrusion / thin",
        signal="fill_ratio", threshold=3.5, threshold_kind="relative",
        units="z", direction="low", min_duration_s=1.0, merge_gap_s=2.0,
        means="A bite is missing from the object's outline.",
        cause="Material is missing — partial clog, skipped extrusion, or a "
              "gap in the perimeter.",
    ),
    DefectSpec(
        key="edge_wobble", label="Edge wobble / ringing",
        signal="wobble_px", threshold=3.0, threshold_kind="relative",
        units="z", direction="high", min_duration_s=1.0, merge_gap_s=2.0,
        means="The side walls stopped being straight and started rippling.",
        cause="Vibration reaching the toolhead — the classic ringing "
              "artifact, expected to track road roughness closely.",
    ),
    DefectSpec(
        key="rough_surface", label="Rough top surface",
        signal="roughness_px", threshold=3.0, threshold_kind="relative",
        units="z", direction="high", min_duration_s=1.0, merge_gap_s=2.0,
        means="The top edge of the object became ragged.",
        cause="The freshly laid line is being disturbed before it solidifies.",
    ),
    DefectSpec(
        key="stringing", label="Stringing",
        signal="stringing", threshold=3.0, threshold_kind="relative",
        units="z", direction="high", min_duration_s=0.5, merge_gap_s=1.5,
        means="Thin strands appeared in the air just above the object.",
        cause="Material oozing from the nozzle during travel moves.",
    ),
)

CATALOG_BY_KEY = {d.key: d for d in CATALOG}


# ------------------------------------------------------------------ signals

def robust_z(v: pd.Series) -> pd.Series:
    """Median/MAD z-score: how unusual each value is for this print.

    Mean/std would be dragged around by the very outliers being looked for.
    """
    v = pd.to_numeric(v, errors="coerce")
    med = v.median()
    mad = (v - med).abs().median()
    if not np.isfinite(mad) or mad <= 0:
        std = v.std()
        if not np.isfinite(std) or std <= 0:
            return pd.Series(np.nan, index=v.index)
        return (v - med) / std
    return (v - med) / (1.4826 * mad)


def local_robust_z(v: pd.Series, window: int = LOCAL_WINDOW) -> pd.Series:
    """Robust z against a *local* baseline rather than the whole video.

    Several signals drift slowly for reasons that are not defects: the object
    grows, so the band the stringing metric looks at sweeps upward across a
    changing outdoor background; light and contrast change as the truck turns.
    A global z-score turns that slow drift into a cluster of "defects" at
    whichever end of the video happens to sit highest.

    Comparing each frame with the minute of print around it removes the drift
    and leaves what actually matters: this moment being unlike its neighbours.
    """
    v = pd.to_numeric(v, errors="coerce")
    roll = v.rolling(window, center=True, min_periods=max(20, window // 10))
    med = roll.median()
    mad = (v - med).abs().rolling(
        window, center=True, min_periods=max(20, window // 10)).median()
    sigma = 1.4826 * mad
    # where the local scatter is degenerate, fall back to the global scale
    fallback = 1.4826 * (v - v.median()).abs().median()
    sigma = sigma.where(sigma > 1e-9, fallback if fallback > 0 else np.nan)
    return (v - med) / sigma


def exceedance(values: pd.Series, direction: str) -> pd.Series:
    """Fold a signal so that "worse" is always "more positive"."""
    if direction == "high":
        return values
    if direction == "low":
        return -values
    if direction == "abs":
        return values.abs()
    raise ValueError(f"unknown direction: {direction!r}")


def within_group_z(values: pd.Series, groups: pd.Series) -> pd.Series:
    """Robust z computed inside each group (used for per-layer comparisons).

    A layer's cross-section legitimately differs from the layer below, so
    "unusually large" only means anything relative to the same layer.
    """
    out = pd.Series(np.nan, index=values.index, dtype=float)
    for _, idx in groups.dropna().groupby(groups.dropna()).groups.items():
        vals = values.loc[idx].dropna()
        if len(vals) < 10:
            continue
        out.loc[vals.index] = robust_z(vals)
    return out


def gate_quality(df: pd.DataFrame, conf_min: float = 0.50) -> pd.Series:
    """Frames where the object was actually tracked, and so can be judged.

    The segmenter occasionally locks onto something else in the frame: the
    object's base centroid jumps hundreds of pixels and its apparent width
    doubles. Measuring "defects" on those frames invents them. The object is
    physically bolted in place and its width barely changes, so anything far
    from the video's own median on either count is a tracking failure, not a
    print defect.
    """
    ok = pd.Series(True, index=df.index)

    if "is_blurry" in df.columns:
        ok &= ~df["is_blurry"].fillna(False).astype(bool)
    if "object_conf" in df.columns:
        ok &= df["object_conf"].fillna(0) >= conf_min
    if "height_mm" in df.columns:
        ok &= df["height_mm"] > 0

    if "centroid_x_px" in df.columns:
        x = df["centroid_x_px"]
        med = x.median()
        mad = (x - med).abs().median() * 1.4826
        ok &= (x - med).abs() <= max(60.0, 6.0 * mad)

    if "width_mm" in df.columns:
        w = df["width_mm"]
        wmed = w.median()
        ok &= w.between(0.6 * wmed, 1.6 * wmed)

    ok = ok.fillna(False)

    # Local support: an isolated good frame inside a stretch where the
    # segmenter kept losing the object is not good evidence. Those lone frames
    # are typically partial masks — the object measures short and narrow — and
    # they are exactly what fakes an "under-extrusion" event.
    support = ok.rolling(SUPPORT_WINDOW, center=True, min_periods=3).mean()
    return ok & (support >= SUPPORT_MIN)


def derive_signals(sig: pd.DataFrame, layer_height_mm: float,
                   smooth_frames: int = 51) -> pd.DataFrame:
    """Add the derived columns the catalogue references.

    Inputs it expects (missing ones simply yield missing defects):
      height_mm, width_mm, centroid_x_px, mm_per_px, area_px, layer_idx

    Everything is computed on quality-gated frames only; rejected frames keep
    NaN so that gaps in the data stay visible as gaps rather than becoming
    fake events.
    """
    df = sig.sort_values("t_video_s").reset_index(drop=True).copy()
    df["valid"] = gate_quality(df)
    g = df["valid"]

    # One constant scale for all differences. Using each frame's own
    # mm_per_px here would be wrong: it varies slightly as the object grows,
    # and multiplying an absolute pixel coordinate by a varying scale
    # manufactures millimetres of drift out of a stationary object.
    s0 = float(df.loc[g, "mm_per_px"].median()) if "mm_per_px" in df else np.nan

    # --- height: collapse below the height already achieved, and growth stalls
    if "height_mm" in df.columns:
        h = df["height_mm"].where(g).rolling(smooth_frames, center=True,
                                             min_periods=5).median()
        df["height_smooth_mm"] = h

        # "Achieved height" must be a height the print actually *held*. A plain
        # cummax is set by the single tallest frame ever measured, so one bad
        # mask permanently inflates it and every later frame looks like a
        # collapse (and like a stall, because nothing beats the spike again).
        # Taking a trailing upper quartile first means a value has to persist
        # over a quarter of the window before it counts as achieved.
        achieved = h.rolling(ACHIEVED_WINDOW, min_periods=ACHIEVED_MIN).quantile(
            0.75).cummax()
        df["height_achieved_mm"] = achieved
        df["height_drop_mm"] = (achieved - h).clip(lower=0)

        grew = achieved.diff().fillna(0) > 0.25 * layer_height_mm
        t = df["t_video_s"]
        last_growth = t.where(grew).ffill()
        df["stall_s"] = (t - last_growth).clip(lower=0)
        df.loc[last_growth.isna(), "stall_s"] = np.nan   # before first growth

    # --- layer shift: sideways step of the base between consecutive layers.
    # Measured per layer, not per frame: a layer shift is by definition a
    # persistent offset, and a per-layer median averages away frame jitter.
    if {"centroid_x_px", "layer_idx"}.issubset(df.columns) and np.isfinite(s0):
        df["x_mm"] = df["centroid_x_px"] * s0
        by_layer = df.loc[g].groupby("layer_idx")["x_mm"]
        # a layer seen in only a handful of frames has an untrustworthy median
        per_layer = by_layer.median()[by_layer.count() >= MIN_LAYER_FRAMES]
        step = per_layer.sort_index().diff().abs()
        df["layer_step_mm"] = df["layer_idx"].map(step)
        df.loc[~g, "layer_step_mm"] = np.nan

    # --- extrusion: how completely the object fills its own silhouette box.
    #
    # Raw mask area cannot be used here. The segmenter routinely returns a
    # mask that is uniformly a few percent small, which shrinks height, width
    # and area together and looks exactly like under-extrusion. The fill ratio
    # area / (height x width) is invariant to that uniform scaling, so it
    # responds to genuine shape changes (a blob, a notch of missing material)
    # and ignores the mask simply being drawn tight. It cuts this video's
    # anomaly rate from 3.0% of frames to 0.2%.
    if {"area_px", "layer_idx"}.issubset(df.columns) and np.isfinite(s0):
        df["area_mm2"] = (df["area_px"] * s0 ** 2).where(g)
        if {"height_mm", "width_mm"}.issubset(df.columns):
            box = df["height_mm"] * df["width_mm"]
            df["fill_ratio"] = (df["area_mm2"] / box.where(box > 0)).where(g)
            # kept for inspection only — the detector normalizes fill_ratio
            # itself against a local baseline (see detect / local_robust_z)
            df["fill_z"] = within_group_z(df["fill_ratio"], df["layer_idx"])

    # blank the raw pixel signals on rejected frames too
    for col in ("roughness_px", "wobble_px", "stringing", "gap_mm"):
        if col in df.columns:
            df.loc[~g, col] = np.nan

    return df


# --------------------------------------------------------- noise-aware limits

def noise_floor(df: pd.DataFrame, spec: DefectSpec) -> float:
    """How large an excursion this video's measurement noise alone produces.

    A threshold below this number cannot detect anything real — it just
    reports jitter. Returns 0.0 when the signal has no meaningful floor
    (relative signals are already noise-normalized by their z-score).
    """
    if spec.threshold_kind != "absolute" or spec.signal not in df.columns:
        return 0.0
    v = pd.to_numeric(df[spec.signal], errors="coerce").dropna()
    if len(v) < 20:
        return 0.0
    # "typical value plus 3 robust sigma" — the level this signal reaches on a
    # video where nothing is wrong, driven purely by measurement scatter
    med = v.median()
    sigma = 1.4826 * (v - med).abs().median()
    return float(med + 3.0 * sigma)


def adaptive_thresholds(df: pd.DataFrame, cfg: dict,
                        catalog: tuple[DefectSpec, ...] = CATALOG,
                        ) -> tuple[dict, dict]:
    """Thresholds that respect both config intent and measurement reality.

    Returns ``(thresholds, notes)``. A configured threshold is honoured unless
    it sits below what this video's noise can produce, in which case it is
    raised and the reason recorded — reporting a defect the data cannot
    resolve is worse than reporting none.
    """
    dcfg = cfg.get("defects", {})
    ncfg = cfg.get("nozzle_gap", {})
    configured = {
        "layer_shift": dcfg.get("layer_shift_mm"),
        "nozzle_gap": ncfg.get("event_gap_mm"),
        "height_collapse": 3.0 * cfg["printer"]["layer_height_mm"],
    }

    thresholds, notes = {}, {}
    for spec in catalog:
        want = configured.get(spec.key) or spec.threshold
        floor = noise_floor(df, spec)
        if spec.threshold_kind == "absolute" and floor > want:
            thresholds[spec.key] = round(float(floor), 3)
            notes[spec.key] = (
                f"raised from {want:g} to {floor:.2f} {spec.units}: this "
                f"video's measurement noise alone reaches {floor:.2f} "
                f"{spec.units}, so anything smaller is unresolvable")
        else:
            thresholds[spec.key] = float(want)

    # print stalls only mean something relative to how long a layer takes here
    if "layer_idx" in df.columns and "t_video_s" in df.columns:
        per_layer_t = df.dropna(subset=["layer_idx"]).groupby(
            "layer_idx")["t_video_s"].min().sort_index()
        cadence = per_layer_t.diff().median()
        if np.isfinite(cadence) and cadence > 0:
            want = max(CATALOG_BY_KEY["print_stall"].threshold, 4.0 * cadence)
            thresholds["print_stall"] = round(float(want), 1)
            notes["print_stall"] = (
                f"a layer takes about {cadence:.0f}s here, so a stall only "
                f"counts past {want:.0f}s")

    return thresholds, notes


# ------------------------------------------------------------------ events

def _raw_events(t_s: np.ndarray, exc: np.ndarray, threshold: float,
                min_duration_s: float, merge_gap_s: float) -> list[dict]:
    """Contiguous runs above `threshold` (held open down to 70% of it),
    merged across short gaps, filtered by minimum duration."""
    open_mask = exc >= threshold
    hold_mask = exc >= threshold * HYSTERESIS

    runs, start = [], None
    for i in range(len(exc)):
        if start is None:
            if open_mask[i]:
                start = i
        elif not hold_mask[i]:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(exc) - 1))

    merged: list[list[int]] = []
    for a, b in runs:
        if merged and t_s[a] - t_s[merged[-1][1]] <= merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    events = []
    for a, b in merged:
        duration = float(t_s[b] - t_s[a])
        if duration < min_duration_s:
            continue
        window = exc[a:b + 1]
        peak_off = int(np.nanargmax(window))
        events.append({
            "start_idx": a, "end_idx": b, "peak_idx": a + peak_off,
            "duration_s": duration,
            "peak_exceedance": float(window[peak_off]),
            "mean_exceedance": float(np.nanmean(window)),
        })
    return events


def severity_of(ratio: float) -> str:
    """How far past threshold the peak got, as a three-level judgement."""
    if ratio >= 2.5:
        return CRITICAL
    if ratio >= 1.5:
        return MAJOR
    return MINOR


def exceedance_series(sig: pd.DataFrame, spec: DefectSpec) -> pd.Series | None:
    """The exact quantity the detector compares against the threshold.

    Factored out so the report can plot the evidence behind every decision on
    the same axis as the threshold line, rather than a different quantity that
    merely looks related.
    """
    if spec.signal not in sig.columns:
        return None
    values = pd.to_numeric(sig[spec.signal], errors="coerce")
    if spec.threshold_kind == "relative":
        values = local_robust_z(values)
    return exceedance(values, spec.direction)


def detect(sig: pd.DataFrame, spec: DefectSpec,
           overrides: dict | None = None) -> pd.DataFrame:
    """Find every occurrence of one defect in the per-frame signal table."""
    if spec.signal not in sig.columns:
        return pd.DataFrame()

    threshold = (overrides or {}).get(spec.key, spec.threshold)
    exc = exceedance_series(sig, spec)

    ok = exc.notna()
    if ok.sum() < 5:
        return pd.DataFrame()
    t_s = sig.loc[ok, "t_video_s"].to_numpy(float)
    raw = sig.index[ok].to_numpy()
    exc_v = exc[ok].to_numpy(float)

    rows = []
    for ev in _raw_events(t_s, exc_v, threshold, spec.min_duration_s,
                          spec.merge_gap_s):
        peak_row = sig.loc[raw[ev["peak_idx"]]]
        ratio = ev["peak_exceedance"] / threshold if threshold else np.nan
        rows.append({
            "defect": spec.key,
            "label": spec.label,
            "severity": severity_of(ratio),
            "severity_ratio": round(float(ratio), 2),
            "start_t_video_s": float(t_s[ev["start_idx"]]),
            "end_t_video_s": float(t_s[ev["end_idx"]]),
            "peak_t_video_s": float(t_s[ev["peak_idx"]]),
            "duration_s": round(ev["duration_s"], 2),
            "peak_value": round(ev["peak_exceedance"], 3),
            "threshold": threshold,
            "units": spec.units,
            "measured_as": spec.threshold_kind,
            "start_frame": int(sig.loc[raw[ev["start_idx"]], "frame_idx"]),
            "end_frame": int(sig.loc[raw[ev["end_idx"]], "frame_idx"]),
            "peak_frame": int(peak_row["frame_idx"]),
            "layer_idx": (int(peak_row["layer_idx"])
                          if pd.notna(peak_row.get("layer_idx")) else pd.NA),
        })
    return pd.DataFrame(rows)


def detect_all(sig: pd.DataFrame, overrides: dict | None = None,
               catalog: tuple[DefectSpec, ...] = CATALOG) -> pd.DataFrame:
    """Run the whole catalogue over one video's per-frame signals."""
    found = [detect(sig, spec, overrides) for spec in catalog]
    found = [f for f in found if not f.empty]
    if not found:
        return pd.DataFrame(columns=["defect", "label", "severity",
                                     "start_t_video_s", "duration_s"])
    out = pd.concat(found, ignore_index=True)
    return out.sort_values("start_t_video_s").reset_index(drop=True)


def coverage(sig: pd.DataFrame, spec: DefectSpec) -> float:
    """Fraction of frames where this defect could actually be judged.

    A defect with no events and 5% coverage was not *absent* — it was mostly
    unmeasurable, and the report has to say so rather than imply a clean print.
    """
    if spec.signal not in sig.columns or len(sig) == 0:
        return 0.0
    return float(pd.to_numeric(sig[spec.signal], errors="coerce").notna().mean())
