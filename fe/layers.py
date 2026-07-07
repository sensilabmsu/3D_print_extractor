from pathlib import Path
import cv2
import numpy as np
import pandas as pd

def mask_edges(mask_path: Path) -> tuple[float, float, float] | None:
    crop = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if crop is None:
        return None
    cols = np.where(crop.max(axis=0) > 127)[0]
    if len(cols) < 5:
        return None
    tops, bottoms = [], []
    for c in cols:
        rows = np.where(crop[:, c] > 127)[0]
        tops.append(rows[0])
        bottoms.append(rows[-1])
        
    return float(np.median(tops)), float(np.median(bottoms)), float(len(cols))

def quad_from_row(r) -> np.ndarray | None:
    try:
        q = np.array([[r[f'bed_q{i}x'], r[f'bed_q{i}y']] for i in range(4)], np.float64)
    
    except KeyError:
        return None

    return None if np.isnan(q).any() else q

def height_series(seg: pd.DataFrame, masks_dir: Path, scale) -> pd.DataFrame:

    rows = []
    for _, r in seg.iterrows():
        if not isinstance(r.get("object_mask_file"), str):
            continue
        edges = mask_edges(masks_dir / r.object_mask_file)
        if edges is None:
            continue
        top, bottom, width_px = edges

        oy = max(0.0, float(r.printed_object_y1) - 10.0)
        ox = max(0.0, float(r.printed_object_x1) - 10.0)
        mid_y = oy + (top + bottom) / 2
        used_quad = scale.update(quad_from_row(r))
        s = scale.mm_per_px(mid_y)
        if s is None:
            continue
        row = {
            "frame_idx": r.frame_idx,
            "height_mm": (bottom - top) * s,
            "width_mm": width_px * s,
            "top_y_px": oy + top,
            "bottom_y_px": oy + bottom,
            "centroid_x_px": ox + width_px / 2,
            "scale_from_quad": used_quad,
        }

        base = scale.px_to_bed_mm(np.array([ox + width_px / 2, oy + bottom]))
        if base is not None:
            row["base_bed_x_mm"], row["base_bed_y_mm"] = base[0]
        rows.append(row)
    return pd.DataFrame(rows)




def detect_layer_steps(heights:pd.DataFrame, layer_height_mm: float, fps_effective: float) -> pd.DataFrame:
    h = heights['height_mm'].rolling(15, center=True, min_periods=5).median()
    h = h.bfill().ffill().to_numpy()

    try:
        import ruptures as rpt
        algo = rpt.Pelt(model='l2', min_size=int(max(5, fps_effective * 3)))
        noise = np.std(np.diff(h)) + 1e-6
        bkps = algo.fit(h.reshape(-1, 1)).predict(pen=3 * noise ** 2 * np.log(len(h)))
        bkps = [0] + [b for b in bkps if b < len(h)]     
    except Exception:
        q = np.round(h / layer_height_mm)
        bkps = [0] + (np.where(np.diff(q) != 0)[0] + 1).tolist()

    
    layers = []
    for i, b in enumerate(bkps):
        nxt = bkps[i + 1] if i + 1 < len(bkps) else len(h)
        seg = h[b:nxt]
        if len(seg) == 0:
            continue
        layers.append({
            "segment_idx": i,
            "start_frame": int(heights["frame_idx"].iloc[b]),
            "end_frame": int(heights["frame_idx"].iloc[min(nxt - 1, len(heights) - 1)]),
            "height_mm": float(np.median(seg)),
        })
    df = pd.DataFrame(layers)
    if df.empty:
        return df
    # assign layer indices from height (robust to missed/merged segments)
    df["layer_idx"] = np.maximum(0, np.round(df["height_mm"] / layer_height_mm)
                                 ).astype(int)
    return df
