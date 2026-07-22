import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.calibrate import Calibration, FrameScale
from fe.config import load_config, video_output_dir
from fe.layers import quad_from_row


def object_top_under_nozzle(mask_path: Path, obj_box: tuple, nozzle_x: float, x_window: int) -> float | None:
    crop = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if crop is None:
        return None
    x1, y1, _, _ = obj_box
    pad = 10
    cx1, cy1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
    lo = int(nozzle_x - x_window - cx1)
    hi = int(nozzle_x + x_window - cx1)
    lo, hi = max(0, lo), min(crop.shape[1], hi)
    if hi <= lo:
        return None
    
    band = crop[:, lo:hi]
    rows = np.where(band.max(axis = 1) > 127)[0]
    if len(rows) == 0:
        return None
    return float(cy1 + rows[0])


def find_events(df: pd.DataFrame, gap_mm: float, min_frames: int) -> pd.DataFrame:
    flagged = (df['gap_mm'] > gap_mm).fillna(False).to_numpy()
    events, start = [], None
    for i, f in enumerate(flagged):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_frames:
                seg = df.iloc[start:i]
                events.append({
                    "start_frame": int(seg["frame_idx"].iloc[0]),
                    "end_frame": int(seg["frame_idx"].iloc[-1]),
                    "start_t_s": float(seg["t_video_s"].iloc[0]),
                    "duration_s": float(seg["t_video_s"].iloc[-1]
                                        - seg["t_video_s"].iloc[0]),
                    "max_gap_mm": float(seg["gap_mm"].max()),
                })
            start = None
    
    return pd.DataFrame(events)


def process_video(video_cfg: dict, cfg: dict) -> None:
    video_path = Path(video_cfg['path'])
    out_dir = video_output_dir(cfg, video_path)
    seg = pd.read_parquet(out_dir / 'segmentation.parquet')
    frames = pd.read_parquet(out_dir / 'frames.parquet')
    seg = seg.merge(frames[["frame_idx", "t_video_s", "is_blurry"]], on="frame_idx")
    calib_path = out_dir / "calibration.json"
    fallback = Calibration.load(calib_path) if calib_path.exists() else None
    scale = FrameScale(cfg['printer']['bed_size_mm'], fallback)   
    ncfg = cfg['nozzle_gap']

    rows = []
    for _, r in seg.iterrows():
        row = {'frame_idx': r.frame_idx, 't_video_s': r.t_video_s, 'gap_mm': np.nan, 'measuring': False}

        if pd.notna(r.get('nozzle_tip_conf')):
            nx = (r.nozzle_tip_x1 + r.nozzle_tip_x2) / 2
            ny = r.nozzle_tip_y2

        elif pd.notna(r.get('toolhead_conf')):
            nx = (r.toolhead_x1 + r.toolhead_x2) / 2
            ny = r.toolhead_y2

        else:
            rows.append(row)
            continue
        has_obj = pd.notna(r.get('printed_object_conf')) and isinstance(r.get('object_mask_file'), str)

        if not (has_obj and r.printed_object_x1 <= nx <= r.printed_object_x2 and not r.is_blurry):
            rows.append(row)
            continue

        obj_box = (r.printed_object_x1, r.printed_object_y1, r.printed_object_x2, r.printed_object_y2)
        top_y = object_top_under_nozzle(out_dir / "masks" / r.object_mask_file,
                                        obj_box, nx, ncfg["x_window_px"])

        if top_y is not None:
            scale.update(quad_from_row(r))
            s = scale.mm_per_px(float(ny))
            if s is not None:
                gap_px = top_y - ny     # positive = visible gap below nozzle
                row["gap_mm"] = gap_px * s
                row["measuring"] = True
        rows.append(row)

    df = pd.DataFrame(rows)
    df["gap_mm_smooth"] = df["gap_mm"].rolling(9, center=True, min_periods=3).median()
    df.to_parquet(out_dir / "nozzle_gap.parquet")

    # Gap events are reported as defects by stage 13 (defect_report.py),
    # which timestamps them and puts them next to every other defect; this
    # stage only needs to produce the per-frame signal and a quick-look plot.
    events = find_events(df, ncfg["event_gap_mm"], ncfg["event_min_frames"])

    fig, ax = plt.subplots(figsize=(14, 4))
    m = df["measuring"]
    ax.plot(df.loc[m, "t_video_s"], df.loc[m, "gap_mm_smooth"], ".", ms=2)
    ax.axhline(ncfg["event_gap_mm"], color="r", ls="--", lw=0.8, label="event threshold")
    ax.set(xlabel="video time (s)", ylabel="apparent gap (mm)",
           title=f"{video_path.stem}: nozzle-object apparent gap "
                 f"({len(events)} events)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "nozzle_gap.png", dpi=130)

    print(f"[07] {video_path.stem}: measured in {m.mean()*100:.0f}% of frames, "
          f"{len(events)} gap excursions -> {out_dir/'nozzle_gap.png'}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for video_cfg in cfg["videos"]:
        if args.video and args.video not in video_cfg["path"]:
            continue
        process_video(video_cfg, cfg)


if __name__ == "__main__":
    main()
