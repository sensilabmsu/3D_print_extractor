"""Layer-by-layer shape of the printed part, measured from every frame.

The idea
--------
A 3D print reveals itself over time. A layer at height z is printed once, but
it stays visible in **every later frame**, so the object's width at that height
can be measured hundreds or thousands of times and the noise averaged away.
That is what this module does: it pools the silhouette across all usable
frames and produces a width profile W(z) with real error bars, one sample per
layer.

The honest limit
----------------
The camera is fixed and sits about 11.5 degrees above the bed plane. A single
viewpoint gives the object's **width** at each height and nothing about its
**depth** (its front-to-back extent), because no frame ever sees the part from
the side or above. The bed slings the part toward and away from the camera,
but that is a pure translation along the viewing direction and reveals no new
shape.

So depth is modelled, not measured, and the model is an explicit choice:

  ``planar``       constant depth — correct for a part that lies in the image
                   plane, such as a pipe elbow whose bend sweeps sideways.
                   The diameter is measured from the top of the part, where
                   the cross-section is a single tube.
  ``axisymmetric`` depth = width at every height — correct for a body of
                   revolution (a cylinder, a cone, a vase).
  a number         depth in mm, if you know it.

The two models can differ by a factor of two in volume, so the reconstruction
reports the number under each rather than hiding the assumption. Everything
that is genuinely measured — W(z), the heights, the outline — is identical
either way.

Voids are invisible too: a silhouette cannot see a bore, so the volume computed
here is the **solid hull**, not the volume of plastic used.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

GRID_MM = 0.2          # one cell per layer
CANVAS_MM = 72.0       # width of the metric canvas
HEIGHT_MM = 48.0       # height of the metric canvas
VOTE = 0.5             # a cell is solid if this fraction of frames say so
MIN_FRAMES_PER_Z = 12  # fewest observations for a height to be trusted
TOP_TUBE_MM = 3.0      # band at the top used to measure the tube diameter


@dataclass
class Profile:
    """The measured shape, layer by layer."""
    z_mm: np.ndarray          # height above the base, one entry per layer
    width_mm: np.ndarray      # median silhouette width at that height
    width_lo: np.ndarray      # 25th percentile across frames
    width_hi: np.ndarray      # 75th percentile across frames
    n_frames: np.ndarray      # how many frames measured this height
    silhouette: np.ndarray    # voted (z, x) binary image, row 0 = base
    grid_mm: float

    @property
    def height_mm(self) -> float:
        return float(self.z_mm.max() - self.z_mm.min() + self.grid_mm)

    @property
    def max_width_mm(self) -> float:
        return float(np.nanmax(self.width_mm))


# ------------------------------------------------------------------ measuring

def _frame_silhouette(crop: np.ndarray, mm_per_px: float, nz: int, nx: int,
                      grid_mm: float) -> np.ndarray | None:
    """One mask crop resampled onto the shared metric grid.

    Anchored at the base centre: the object grows upward, so its base is the
    one landmark that does not move, which makes it the right origin for
    stacking thousands of frames on top of each other.
    """
    ys, xs = np.nonzero(crop > 127)
    if len(ys) < 20:
        return None
    base = ys.max()
    band = ys >= base - max(3.0, 2.0 / max(mm_per_px, 1e-6))
    if band.sum() < 10:
        return None
    cx = xs[band].mean()

    gz = np.round((base - ys) * mm_per_px / grid_mm).astype(int)
    gx = np.round((xs - cx) * mm_per_px / grid_mm).astype(int) + nx // 2
    ok = (gz >= 0) & (gz < nz) & (gx >= 0) & (gx < nx)
    if ok.sum() < 20:
        return None
    sil = np.zeros((nz, nx), np.uint8)
    sil[gz[ok], gx[ok]] = 1
    return cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _row_width(row: np.ndarray, grid_mm: float) -> float:
    idx = np.flatnonzero(row)
    return (idx[-1] - idx[0] + 1) * grid_mm if len(idx) else np.nan


def build_profile(frames: pd.DataFrame, masks_dir, grid_mm: float = GRID_MM,
                  progress=None) -> Profile | None:
    """Pool every usable frame into one width-per-height profile.

    ``frames`` needs columns: object_mask_file, mm_per_px.

    The vote at each height only counts frames that had **already printed that
    height**. Averaging over all frames instead would drag the top of the
    object toward "empty", because most frames were recorded before it existed.
    """
    nz = int(HEIGHT_MM / grid_mm)
    nx = int(CANVAS_MM / grid_mm)
    votes = np.zeros((nz, nx), np.float32)
    seen = np.zeros(nz, np.float32)          # frames that reached each height
    widths: list[list[float]] = [[] for _ in range(nz)]

    n_used = 0
    for i, (_, r) in enumerate(frames.iterrows()):
        if progress is not None and i % 200 == 0:
            progress(i, len(frames))
        if not isinstance(r.get("object_mask_file"), str):
            continue
        crop = cv2.imread(str(masks_dir / r["object_mask_file"]),
                          cv2.IMREAD_GRAYSCALE)
        if crop is None:
            continue
        s = float(r.get("mm_per_px", np.nan))
        if not np.isfinite(s) or s <= 0:
            continue
        sil = _frame_silhouette(crop, s, nz, nx, grid_mm)
        if sil is None:
            continue

        rows = np.flatnonzero(sil.any(axis=1))
        if len(rows) == 0:
            continue
        top = rows.max()
        votes[:top + 1] += sil[:top + 1]
        seen[:top + 1] += 1.0
        for z in rows:
            widths[z].append(_row_width(sil[z], grid_mm))
        n_used += 1

    if n_used < MIN_FRAMES_PER_Z:
        return None

    keep = seen >= MIN_FRAMES_PER_Z
    if not keep.any():
        return None
    zmax = int(np.flatnonzero(keep).max())

    consensus = np.zeros_like(votes, np.uint8)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = votes[:zmax + 1] / seen[:zmax + 1, None]
    consensus[:zmax + 1] = (np.nan_to_num(frac) > VOTE).astype(np.uint8)
    consensus = _clean(consensus)

    z_mm, w_med, w_lo, w_hi, n_obs = [], [], [], [], []
    for z in range(zmax + 1):
        vals = np.array([v for v in widths[z] if np.isfinite(v)])
        if len(vals) < MIN_FRAMES_PER_Z:
            continue
        z_mm.append(z * grid_mm)
        w_med.append(float(np.median(vals)))
        w_lo.append(float(np.percentile(vals, 25)))
        w_hi.append(float(np.percentile(vals, 75)))
        n_obs.append(len(vals))

    if len(z_mm) < 5:
        return None
    return Profile(np.array(z_mm), np.array(w_med), np.array(w_lo),
                   np.array(w_hi), np.array(n_obs), consensus, grid_mm)


def _clean(sil: np.ndarray) -> np.ndarray:
    """Largest connected blob, holes filled, outline smoothed."""
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8),
                           iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(sil, connectivity=8)
    if n <= 1:
        return sil
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sil = (labels == keep).astype(np.uint8)
    ff = sil.copy()
    h, w = sil.shape
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    sil |= (ff == 0).astype(np.uint8)
    return (cv2.medianBlur(sil * 255, 5) > 127).astype(np.uint8)


# ------------------------------------------------------------------ depth

def tube_diameter(profile: Profile, band_mm: float = TOP_TUBE_MM) -> float:
    """Diameter measured at the top of the part.

    At the very top only one tube is present, so its silhouette width there is
    its true diameter — the one depth measurement a single view can honestly
    make. Below that the silhouette may span a bend or two arms and is wider
    than the tube itself.
    """
    z, w = profile.z_mm, profile.width_mm
    ok = profile.n_frames >= MIN_FRAMES_PER_Z
    if not ok.any():
        return float(np.nanmedian(w))
    z_top = z[ok].max()
    band = ok & (z >= z_top - band_mm)
    return float(np.median(w[band])) if band.any() else float(np.median(w[ok]))


def depth_for(profile: Profile, model: str = "planar") -> np.ndarray:
    """Depth at each height, under the chosen model. See the module docstring."""
    if model == "axisymmetric":
        return profile.width_mm.copy()
    if model == "planar":
        return np.full_like(profile.width_mm, tube_diameter(profile))
    try:
        return np.full_like(profile.width_mm, float(model))
    except (TypeError, ValueError):
        raise ValueError(f"unknown depth model: {model!r}")


# ------------------------------------------------------------------ geometry

def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(row)
    if len(idx) == 0:
        return []
    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[brk + 1]]
    ends = np.r_[idx[brk], idx[-1]]
    return list(zip(starts, ends))


def cross_sections(profile: Profile, depth_mm: np.ndarray) -> pd.DataFrame:
    """Per-layer table: width, depth, area, and running volume.

    Each separate run of solid pixels in a row becomes its own elliptical
    cross-section. That matters for a bent part: a horizontal slice through an
    elbow can cut both arms, and treating the row as one wide blob would
    invent material in the gap between them.
    """
    rows = []
    g = profile.grid_mm
    z0 = int(round(profile.z_mm[0] / g))
    for i, z in enumerate(profile.z_mm):
        row = profile.silhouette[z0 + i]
        segs = _runs(row)
        if not segs:
            continue
        d = float(depth_mm[i])
        area = sum(np.pi / 4.0 * ((b - a + 1) * g) * d for a, b in segs)
        rows.append({
            "layer": int(round(z / g)),
            "z_mm": float(z),
            "width_mm": float(profile.width_mm[i]),
            "width_lo_mm": float(profile.width_lo[i]),
            "width_hi_mm": float(profile.width_hi[i]),
            "depth_mm": d,
            "n_segments": len(segs),
            "solid_width_mm": float(sum((b - a + 1) * g for a, b in segs)),
            "area_mm2": float(area),
            "n_frames": int(profile.n_frames[i]),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["volume_mm3"] = (df["area_mm2"] * g).cumsum()
    return df


def build_volume(profile: Profile, depth_mm: np.ndarray) -> np.ndarray | None:
    """Voxelise the part: every run becomes an elliptical tube cross-section."""
    g = profile.grid_mm
    z0 = int(round(profile.z_mm[0] / g))
    nz = len(profile.z_mm)
    sub = profile.silhouette[z0:z0 + nz]
    xs = np.flatnonzero(sub.any(axis=0))
    if len(xs) == 0:
        return None
    sub = sub[:, xs.min():xs.max() + 1]
    nx = sub.shape[1]
    ny = int(np.ceil(max(depth_mm) / g)) + 4
    pad = 2
    vol = np.zeros((nz + 2 * pad, ny + 2 * pad, nx + 2 * pad), np.uint8)
    yc = (ny + 2 * pad) // 2

    for i in range(nz):
        half_d = 0.5 * depth_mm[i] / g
        if half_d <= 0:
            continue
        for a, b in _runs(sub[i]):
            w = b - a + 1
            xc = (a + b) / 2.0
            for x in range(a, b + 1):
                # elliptical cross-section: full depth at the centre of the
                # run, tapering to nothing at its edges
                t = (x - xc) / max(w / 2.0, 1e-6)
                hz = half_d * np.sqrt(max(0.0, 1.0 - t * t))
                k = int(round(hz))
                if k <= 0:
                    continue
                vol[i + pad, yc - k:yc + k + 1, x + pad] = 1
    return vol


def hull_volume_mm3(sections: pd.DataFrame, grid_mm: float) -> float:
    return float(sections["area_mm2"].sum() * grid_mm) if not sections.empty else 0.0


# ------------------------------------------------------------------ checking

def frame_agreement(profile: Profile, crop: np.ndarray, mm_per_px: float
                    ) -> tuple[float, np.ndarray] | None:
    """How well the reconstruction explains one real frame.

    The model is the finished part, so it is truncated at the height the object
    had actually reached in this frame before comparing. Returns the
    intersection-over-union with the observed mask, and the model's outline in
    the crop's own pixel coordinates so it can be drawn on the frame.

    IoU against frames the model was built from is not an independent test —
    it is a goodness-of-fit. It catches the failures that matter here: a
    reconstruction that has drifted sideways, lost the taper, or been distorted
    by a bad scale.
    """
    nz, nx = profile.silhouette.shape
    g = profile.grid_mm
    obs = _frame_silhouette(crop, mm_per_px, nz, nx, g)
    if obs is None:
        return None
    rows = np.flatnonzero(obs.any(axis=1))
    if len(rows) == 0:
        return None
    top = int(rows.max())

    model = profile.silhouette.copy()
    model[top + 1:] = 0                      # the part had not grown past here
    inter = np.logical_and(model, obs).sum()
    union = np.logical_or(model, obs).sum()
    if union == 0:
        return None

    # model outline back in crop pixels, inverting _frame_silhouette's anchor
    ys, xs = np.nonzero(crop > 127)
    base = ys.max()
    band = ys >= base - max(3.0, 2.0 / max(mm_per_px, 1e-6))
    cx = xs[band].mean() if band.sum() >= 10 else xs.mean()
    contours, _ = cv2.findContours(model, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    px = cx + (c[:, 0] - nx // 2) * g / mm_per_px
    py = base - c[:, 1] * g / mm_per_px
    return float(inter / union), np.column_stack([px, py])


def agreement_scores(profile: Profile, frames: pd.DataFrame, masks_dir,
                     limit: int = 400) -> pd.DataFrame:
    """IoU of the reconstruction against a sample of the observed frames."""
    take = frames.iloc[np.linspace(0, len(frames) - 1,
                                   min(limit, len(frames))).astype(int)]
    rows = []
    for _, r in take.iterrows():
        if not isinstance(r.get("object_mask_file"), str):
            continue
        crop = cv2.imread(str(masks_dir / r["object_mask_file"]),
                          cv2.IMREAD_GRAYSCALE)
        s = float(r.get("mm_per_px", np.nan))
        if crop is None or not np.isfinite(s) or s <= 0:
            continue
        got = frame_agreement(profile, crop, s)
        if got is None:
            continue
        rows.append({"frame_idx": int(r["frame_idx"]), "iou": got[0],
                     "t_video_s": float(r.get("t_video_s", np.nan))})
    return pd.DataFrame(rows)


def split_half(frames: pd.DataFrame, masks_dir, grid_mm: float = GRID_MM
               ) -> tuple[Profile | None, Profile | None]:
    """Rebuild the profile from two disjoint halves of the frames.

    Two independent halves of the same recording should agree. Where they do
    not, the disagreement is the measurement's own noise — which is the only
    honest error bar available without a reference part to measure against.
    """
    a = frames.iloc[0::2]
    b = frames.iloc[1::2]
    return (build_profile(a, masks_dir, grid_mm),
            build_profile(b, masks_dir, grid_mm))


def compare(p: Profile, q: Profile) -> dict:
    """Agreement between two profiles, on the heights they share."""
    if p is None or q is None:
        return {}
    lo = max(p.z_mm.min(), q.z_mm.min())
    hi = min(p.z_mm.max(), q.z_mm.max())
    grid = np.arange(lo, hi + 1e-9, p.grid_mm)
    wp = np.interp(grid, p.z_mm, p.width_mm)
    wq = np.interp(grid, q.z_mm, q.width_mm)
    diff = wp - wq
    return {
        "overlap_mm": float(hi - lo),
        "width_mean_abs_diff_mm": float(np.mean(np.abs(diff))),
        "width_p95_abs_diff_mm": float(np.percentile(np.abs(diff), 95)),
        "height_diff_mm": float(p.height_mm - q.height_mm),
    }
