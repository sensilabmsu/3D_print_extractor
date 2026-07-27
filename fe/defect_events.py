
from dataclasses import dataclass

import numpy as np
import pandas as pd

HYSTERESIS = 0.70       
MIN_LAYER_FRAMES = 20    
ACHIEVED_WINDOW = 151    
ACHIEVED_MIN = 30       
SUPPORT_WINDOW = 41      
SUPPORT_MIN = 0.50       
LOCAL_WINDOW = 601      
MINOR, MAJOR, CRITICAL = "minor", "major", "critical"


@dataclass(frozen=True)
class DefectSpec:
    """One kind of print defect and how to recognise it in a signal."""
    key: str                 
    label: str              
    signal: str              
    threshold: float        
    threshold_kind: str      
    units: str             
    direction: str          
    min_duration_s: float    
    merge_gap_s: float       
    means: str               
    cause: str              


CATALOG: tuple[DefectSpec, ...] = (
    DefectSpec(
        key="height_collapse", label="Height collapse",
        signal="height_drop_mm", threshold=0.6, threshold_kind="absolute",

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



def robust_z(v: pd.Series) -> pd.Series:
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
    out = pd.Series(np.nan, index=values.index, dtype=float)
    for _, idx in groups.dropna().groupby(groups.dropna()).groups.items():
        vals = values.loc[idx].dropna()
        if len(vals) < 10:
            continue
        out.loc[vals.index] = robust_z(vals)
    return out


def gate_quality(df: pd.DataFrame, conf_min: float = 0.50) -> pd.Series:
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


    support = ok.rolling(SUPPORT_WINDOW, center=True, min_periods=3).mean()
    return ok & (support >= SUPPORT_MIN)


def derive_signals(sig: pd.DataFrame, layer_height_mm: float,
                   smooth_frames: int = 51) -> pd.DataFrame:

    df = sig.sort_values("t_video_s").reset_index(drop=True).copy()
    df["valid"] = gate_quality(df)
    g = df["valid"]


    s0 = float(df.loc[g, "mm_per_px"].median()) if "mm_per_px" in df else np.nan

    # --- height: collapse below the height already achieved, and growth stalls
    if "height_mm" in df.columns:
        h = df["height_mm"].where(g).rolling(smooth_frames, center=True,
                                             min_periods=5).median()
        df["height_smooth_mm"] = h


        achieved = h.rolling(ACHIEVED_WINDOW, min_periods=ACHIEVED_MIN).quantile(
            0.75).cummax()
        df["height_achieved_mm"] = achieved
        df["height_drop_mm"] = (achieved - h).clip(lower=0)

        grew = achieved.diff().fillna(0) > 0.25 * layer_height_mm
        t = df["t_video_s"]
        last_growth = t.where(grew).ffill()
        df["stall_s"] = (t - last_growth).clip(lower=0)
        df.loc[last_growth.isna(), "stall_s"] = np.nan   # before first growth


    if {"centroid_x_px", "layer_idx"}.issubset(df.columns) and np.isfinite(s0):
        df["x_mm"] = df["centroid_x_px"] * s0
        by_layer = df.loc[g].groupby("layer_idx")["x_mm"]
        # a layer seen in only a handful of frames has an untrustworthy median
        per_layer = by_layer.median()[by_layer.count() >= MIN_LAYER_FRAMES]
        step = per_layer.sort_index().diff().abs()
        df["layer_step_mm"] = df["layer_idx"].map(step)
        df.loc[~g, "layer_step_mm"] = np.nan


    if {"area_px", "layer_idx"}.issubset(df.columns) and np.isfinite(s0):
        df["area_mm2"] = (df["area_px"] * s0 ** 2).where(g)
        if {"height_mm", "width_mm"}.issubset(df.columns):
            box = df["height_mm"] * df["width_mm"]
            df["fill_ratio"] = (df["area_mm2"] / box.where(box > 0)).where(g)
 
            df["fill_z"] = within_group_z(df["fill_ratio"], df["layer_idx"])

    for col in ("roughness_px", "wobble_px", "stringing", "gap_mm"):
        if col in df.columns:
            df.loc[~g, col] = np.nan

    return df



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

    med = v.median()
    sigma = 1.4826 * (v - med).abs().median()
    return float(med + 3.0 * sigma)


def adaptive_thresholds(df: pd.DataFrame, cfg: dict,
                        catalog: tuple[DefectSpec, ...] = CATALOG,
                        ) -> tuple[dict, dict]:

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
    if ratio >= 2.5:
        return CRITICAL
    if ratio >= 1.5:
        return MAJOR
    return MINOR


def exceedance_series(sig: pd.DataFrame, spec: DefectSpec) -> pd.Series | None:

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

    if spec.signal not in sig.columns or len(sig) == 0:
        return 0.0
    return float(pd.to_numeric(sig[spec.signal], errors="coerce").notna().mean())
