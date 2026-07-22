"""Per-frame defect *signals* measured from mask crops and stabilized pixels.

Each function here answers "how bad does this frame look, numerically" for one
kind of problem. None of them decide whether a defect occurred — that is
fe.defect_events' job, which needs the whole video to know what "unusual"
means for this print.

All of these read the padded object mask crops written by
fe.segment.save_object_mask, so they are cheap: no video decode except for
`stringing`, which needs the actual pixels above the object.
"""

import cv2
import numpy as np

MIN_COLS = 20        # narrower masks carry no usable edge profile
MIN_ROWS = 20


def _highpass_std(profile: np.ndarray, highpass_px: int) -> float | None:
    """Std of a 1-D profile after removing its smooth trend.

    The object's real silhouette is a smooth curve; defects are the
    high-frequency residue left when that curve is subtracted.
    """
    if len(profile) < MIN_COLS:
        return None
    k = max(5, 2 * highpass_px + 1) | 1          # odd kernel
    smooth = cv2.GaussianBlur(profile.reshape(1, -1).astype(np.float32),
                              (k, 1), 0).ravel()
    return float(np.std(profile - smooth))


def top_edge_roughness(mask_crop: np.ndarray, highpass_px: int) -> float | None:
    """Raggedness of the object's top edge, in pixels.

    A clean print's top edge is smooth; material disturbed before it solidifies
    leaves a high-frequency ripple.
    """
    cols = np.where(mask_crop.max(axis=0) > 127)[0]
    if len(cols) < MIN_COLS:
        return None
    top = np.array([np.argmax(mask_crop[:, c] > 127) for c in cols], float)
    return _highpass_std(top, highpass_px)


def side_edge_wobble(mask_crop: np.ndarray, highpass_px: int) -> float | None:
    """Waviness of the object's left and right walls, in pixels.

    Vibration reaching the toolhead prints as ringing — the walls stop being
    straight and start rippling. Measured as the high-frequency deviation of
    each side profile, averaged over the two sides.

    The top 15% of rows are skipped: that band is the layer currently being
    printed, which is legitimately uneven and would swamp the signal.
    """
    rows = np.where(mask_crop.max(axis=1) > 127)[0]
    if len(rows) < MIN_ROWS:
        return None
    rows = rows[int(0.15 * len(rows)):]          # drop the in-progress layer
    if len(rows) < MIN_ROWS:
        return None

    left, right = [], []
    for r in rows:
        cols = np.where(mask_crop[r] > 127)[0]
        if len(cols) == 0:
            continue
        left.append(cols[0])
        right.append(cols[-1])
    if len(left) < MIN_ROWS:
        return None

    sides = [_highpass_std(np.asarray(s, float), highpass_px)
             for s in (left, right)]
    sides = [s for s in sides if s is not None]
    return float(np.mean(sides)) if sides else None


def stringing_score(gray_stab: np.ndarray, obj_top_y: float,
                    x1: float, x2: float, band_px: int) -> float | None:
    """Edge density in the empty band just above the object.

    Nothing should be there. Strands of oozed filament show up as edges.
    """
    y0 = int(max(0, obj_top_y - band_px))
    y1 = int(max(0, obj_top_y - 2))
    xa, xb = int(max(0, x1)), int(min(gray_stab.shape[1], x2))
    if y1 <= y0 or xb <= xa:
        return None
    band = gray_stab[y0:y1, xa:xb]
    if band.size == 0:
        return None
    edges = cv2.Canny(band, 60, 140)
    return float((edges > 0).mean())
