import json
from pathlib import Path
import cv2
import numpy as np

MIN_QUAD_SAMPLES = 10   # fewest pooled edge samples for a trustworthy scale model


def homography_from_corners(corners_px: np.ndarray, bed_size_mm: float) -> np.ndarray:
    dst = np.array([[0,0], [bed_size_mm, 0], [bed_size_mm, bed_size_mm], [0, bed_size_mm]],np.float32)
    H, _ = cv2.findHomography(corners_px.astype(np.float32), dst)

    return H

def mm_per_px_at(corners_px: np.ndarray, bed_size_mm: float) -> dict:
    fl, fr, br, bl = corners_px
    front_px = np.linalg.norm(fr - fl)
    back_px = np.linalg.norm(br - bl)
    front_y = (fl[1] + fr[1]) / 2
    back_y = (bl[1] + br[1]) / 2
    s_front = bed_size_mm / front_px
    s_back = bed_size_mm / back_px
    slope = (s_front - s_back) / (front_y - back_y) if front_y != back_y else 0.0

    return {
        "mm_per_px_front": float(s_front),
        "mm_per_px_back": float(s_back),
        "front_edge_y_px": float(front_y),
        "back_edge_y_px": float(back_y),
        "slope_mm_per_px_per_y": float(slope),        
    }


def fit_bed_quad(mask: np.ndarray) -> np.ndarray | None:
    m= (mask.astype(np.uint8)) * 255 if mask.dtype == bool else mask
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    
    c = max(contours, key = cv2.contourArea)
    if cv2.contourArea(c) < 5000:
        return None
    
    peri = cv2.arcLength(c, True)
    for eps in (0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4:
            return order_corners(approx.reshape(4,2).astype(np.float64))
        
    rect = cv2.minAreaRect(c)
    return order_corners(cv2.boxPoints(rect).astype(np.float64))


def order_corners(quad: np.ndarray) -> np.ndarray:
    idx = np.argsort(quad[:,1])
    back, front = quad[idx[:2]], quad[idx[2:]]
    fl, fr = front[np.argsort(front[:,0])]
    bl, br = back[np.argsort(back[:,0])]
    return np.array([fl, fr, br, bl])



class FrameScale:
    """Per-frame metric scale from the bed quad (preferred) with a global
    Calibration fallback when the quad is occluded or mis-fit."""

    def __init__(self, bed_size_mm: float, fallback: "Calibration | None" = None):
        self.bed_size_mm = bed_size_mm
        self.fallback = fallback
        self._H = None
        self._quad = None

    def update(self, quad: np.ndarray | None) -> bool:
        """Returns True if the quad produced a usable homography."""
        self._H, self._quad = None, None
        if quad is None:
            return False
        fl, fr, br, bl = quad
        front = np.linalg.norm(fr - fl)
        back = np.linalg.norm(br - bl)
        # sanity: perspective shrinks the back edge, never by more than ~2.5x
        if front < 50 or back < 50 or not (0.4 < back / front < 1.6):
            return False
        self._H = homography_from_corners(quad, self.bed_size_mm)
        self._quad = quad
        return True

    def mm_per_px(self, y_px: float) -> float | None:
        if self._quad is not None:
            d = mm_per_px_at(self._quad, self.bed_size_mm)
            return d["mm_per_px_front"] + d["slope_mm_per_px_per_y"] * (
                y_px - d["front_edge_y_px"])
        if self.fallback is not None:
            return self.fallback.mm_per_px(y_px)
        return None

    def px_to_bed_mm(self, pts_px: np.ndarray) -> np.ndarray | None:
        H = self._H if self._H is not None else (
            self.fallback.H if self.fallback is not None else None)
        if H is None:
            return None
        pts = pts_px.reshape(-1, 1, 2).astype(np.float64)
        return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


QUAD_COLS = [f"bed_q{i}{a}" for i in range(4) for a in "xy"]


def quad_from_row(r) -> np.ndarray | None:
    """Rebuild the bed quad (FL, FR, BR, BL) from a segmentation.parquet row."""
    try:
        q = np.array([[r[f"bed_q{i}x"], r[f"bed_q{i}y"]] for i in range(4)],
                     np.float64)
    except KeyError:
        return None
    return None if np.isnan(q).any() else q


def fit_scale_from_quads(quads: list, bed_size_mm: float):
    """Robust global mm_per_px(image_row) from many pooled bed quads.

    Why this exists: a *single* frame's bed quad is often a half-bed fit when
    the toolhead or the growing object hides part of the plate, which inflates
    mm/px by ~2x. Pooling every frame's quad and fitting one line fixes that.

    On a ground plane, px-per-mm (= 1/scale) is linear in the image row, so
    that is what gets fitted, with three rounds of MAD outlier rejection.
    Returns a callable ``scale(y_px) -> mm_per_px``, or None if there is not
    enough evidence.
    """
    fs = FrameScale(bed_size_mm)
    ys, ss = [], []
    for quad in quads:
        if quad is None or not fs.update(quad):
            continue
        d = mm_per_px_at(quad, bed_size_mm)
        ys += [d["front_edge_y_px"], d["back_edge_y_px"]]
        ss += [d["mm_per_px_front"], d["mm_per_px_back"]]
    if len(ss) < MIN_QUAD_SAMPLES:
        return None

    y = np.array(ys)
    u = 1.0 / np.array(ss)          # px per mm, linear in y on a ground plane
    keep = np.ones(len(y), bool)
    coef = np.polyfit(y, u, 1)
    for _ in range(3):
        resid = np.abs(u - np.polyval(coef, y))
        mad = np.median(resid[keep]) + 1e-9
        keep = resid <= 3.0 * 1.4826 * mad
        if keep.sum() < 2:
            break
        coef = np.polyfit(y[keep], u[keep], 1)

    def scale_fn(y_px: float) -> float | None:
        upx = np.polyval(coef, y_px)
        return float(1.0 / upx) if upx > 1e-6 else None

    return scale_fn


def fit_scale_model(seg, bed_size_mm: float):
    """Global mm_per_px(row) from every bed quad in a segmentation.parquet."""
    if not all(c in seg.columns for c in QUAD_COLS):
        return None
    quads = [quad_from_row(r) for _, r in seg.dropna(subset=QUAD_COLS).iterrows()]
    return fit_scale_from_quads(quads, bed_size_mm)


class Calibration:
    def __init__(self, data: dict):
        self.data = data
        self.H = np.array(data["homography"])

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        with open(path) as f:
            return cls(json.load(f))

    def save(self, path: str | Path):
        with open(path, "w") as f:
            json.dump(self.data, f, indent=2)

    def mm_per_px(self, y_px: float) -> float:
        """Scale at a given image row (bed-position dependent)."""
        d = self.data
        return d["mm_per_px_front"] + d["slope_mm_per_px_per_y"] * (
            y_px - d["front_edge_y_px"])

    def px_to_bed_mm(self, pts_px: np.ndarray) -> np.ndarray:
        """Project image points onto the bed plane (mm coordinates)."""
        pts = pts_px.reshape(-1, 1, 2).astype(np.float64)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)
