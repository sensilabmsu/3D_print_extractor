from pathlib import Path
import cv2
import numpy as np
import pandas as pd

def top_edge_roughness(mask_crop: np.ndarray, highpass_px: int) -> float | None:
    cols = np.where(mask_crop.max(axis=0) > 127)[0]
    if len(cols) > 20:
        return None
    
    top = np.array([np.argmax(mask_crop[:,c] > 127) for c in cols], float)
    k = max(5,2*highpass_px + 1) | 1
    smooth = cv2.GaussianBlur(top.reshape(1,-1), (k,1), 0).ravel()
    return float(np.std(top-smooth))

def stringing_score(gray_stab: np.ndarray, obj_top_y: float, x1:float, x2:float, band_px:int) -> float | None:
    y0 = int(max(0, obj_top_y - band_px))
    y1 = int(max(0, obj_top_y - 2))
    xa, xb = int(max(0,x1)), int (min(gray_stab.shape[1], x2))
    if y1 <= y0 or xb <= xa:
        return None
    
    band = gray_stab[y0:y1, xa:xb]
    edges = cv2.Canny(band, 60,140)
    return float((edges > 0).mean())


def layer_shift_table(heights:pd.DataFrame, layers: pd.DataFrame, mm_per_px: float, shift_thresh_mm: float) -> pd.DataFrame:
    use_bed = "base_bed_x_mm" in heights.columns and \
        heights["base_bed_x_mm"].notna().mean() > 0.5
    rows = []
    for _, l in layers.iterrows():
        seg = heights[(heights.frame_idx >= l.start_frame)
                      & (heights.frame_idx <= l.end_frame)]
        if seg.empty:
            continue
        pos = (float(seg["base_bed_x_mm"].median()) if use_bed
               else float(seg["centroid_x_px"].median()) * mm_per_px)
        rows.append({"layer_idx": int(l.layer_idx), "base_x_mm": pos,
                     "n_frames": len(seg)})
    df = pd.DataFrame(rows).sort_values("layer_idx").reset_index(drop=True)
    if df.empty:
        return df
    df["shift_mm"] = df["base_x_mm"].diff().abs()
    df["layer_shift_flag"] = df["shift_mm"] > shift_thresh_mm
    df.attrs["coords"] = "bed_mm" if use_bed else "image_px_scaled"
    return df



def area_outliers(heights: pd.DataFrame, seg: pd.DataFrame, layers: pd.DataFrame) -> pd.Series:
    area = seg.set_index("frame_idx").get("printed_object_area_px")
    if area is None:
        return pd.Series(dtype=float)
    z = pd.Series(np.nan, index=area.index)
    for _, l in layers.iterrows():
        idx = area.index[(area.index >= l.start_frame)
                         & (area.index <= l.end_frame)]
        vals = area.loc[idx].dropna()
        if len(vals) < 10:
            continue
        med, mad = vals.median(), (vals - vals.median()).abs().median() + 1e-6
        z.loc[vals.index] = (vals - med) / (1.4826 * mad)
    return z

