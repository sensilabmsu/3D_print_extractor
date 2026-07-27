import cv2
import numpy as np

MIN_COLS = 20        # narrower masks carry no usable edge profile
MIN_ROWS = 20


def _highpass_std(profile: np.ndarray, highpass_px: int) -> float | None:
    if len(profile) < MIN_COLS:
        return None
    k = max(5, 2 * highpass_px + 1) | 1          # odd kernel
    smooth = cv2.GaussianBlur(profile.reshape(1, -1).astype(np.float32),
                              (k, 1), 0).ravel()
    return float(np.std(profile - smooth))


def top_edge_roughness(mask_crop: np.ndarray, highpass_px: int) -> float | None:

    cols = np.where(mask_crop.max(axis=0) > 127)[0]
    if len(cols) < MIN_COLS:
        return None
    top = np.array([np.argmax(mask_crop[:, c] > 127) for c in cols], float)
    return _highpass_std(top, highpass_px)


def side_edge_wobble(mask_crop: np.ndarray, highpass_px: int) -> float | None:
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
