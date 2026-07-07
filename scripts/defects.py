import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.calibrate import Calibration
from fe.config import load_config, video_output_dir
from fe.defects import (area_outliers, layer_shift_table, stringing_score, top_edge_roughness)
from fe.io_video import iter_frames
from fe.stabilize import warp_frame

def process_video(video_cfg: dict, cfg: dict) -> None:
    video_path = Path(video_cfg['path'])
    out_dir = video_output_dir(cfg, video_path)
    seg = pd.read_parquet(out_dir / 'segmentation.parquet').set_index('frame_idx')
    stab = pd.read_parquet(out_dir / 'stabilization.parquet').set_index('frame_idx')
    heights = pd.read_parquet(out_dir / "heights.parquet")
    layers = pd.read_parquet(out_dir / "layers.parquet")
    frames_meta = pd.read_parquet(out_dir / "frames.parquet")
    calib_path = out_dir / "calibration.json"

    calib = Calibration.load(calib_path) if calib_path.exists() else None
    dcfg = cfg['defects']
    masks_dir = out_dir / 'masks'
    stride = cfg['frames']['analysis_stride']

    h_by_frame = heights.set_index('frame_idx')
    rows = []

    n_expected = len(seg)

    for frame_idx, frame in tqdm(iter_frames(video_path, stride=stride), total=n_expected, unit='frame', desc=f"{video_path.stem}"):
        if frame_idx not in seg.index:
            continue
        r = seg.loc[frame_idx]
        if not isinstance(r.get('object_mask_file'), str):
            continue
        row = {'frame_idx': frame_idx}

        mask_crop = cv2.imread(str(masks_dir / r.object_mask_file), cv2.IMREAD_GRAYSCALE)

        if mask_crop is not None:
            row['roughness_px'] = top_edge_roughness(mask_crop, dcfg['roughness_highpass_px'])

        if frame_idx in h_by_frame.index:
            s = stab.loc[frame_idx] if frame_idx in stab.index else None
            if s is not None and s['ok']:
                M = np.array([[s.m0, s.m1, s.m2], [s.m3, s.m4, s.m5]])
                gray = cv2.cvtColor(warp_frame(frame, M), cv2.COLOR_BGR2GRAY)
                hh = h_by_frame.loc[frame_idx]
                row['stringing'] = stringing_score(
                    gray, hh.top_y_px, r.printed_object_x1,
                    r.printed_object_x2, dcfg["stringing_band_px"]                    
                )

        rows.append(row)


    df = pd.DataFrame(rows)
    seg_reset = seg.reset_index()
    df["blob_z"] = df["frame_idx"].map(
        area_outliers(heights, seg_reset, layers))
    df = df.merge(frames_meta[["frame_idx", "t_video_s"]], on="frame_idx")
    df.to_parquet(out_dir / "defects.parquet")

    if calib is not None:
        mm_per_px = calib.mm_per_px(float(heights["bottom_y_px"].median()))
    else:
        q = seg_reset
        if {"bed_q0x", "bed_q1x"}.issubset(q.columns):
            front_px = np.hypot(q.bed_q1x - q.bed_q0x, q.bed_q1y - q.bed_q0y)
            mm_per_px = cfg["printer"]["bed_size_mm"] / float(front_px.median())
        else:
            mm_per_px = np.nan
    shifts = layer_shift_table(heights, layers, mm_per_px,
                               dcfg["layer_shift_mm"])
    shifts.to_csv(out_dir / "layer_shifts.csv", index=False)

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for ax, col, label in [(axes[0], "roughness_px", "top-edge roughness (px)"),
                           (axes[1], "stringing", "stringing edge density"),
                           (axes[2], "blob_z", "area outlier z-score")]:
        if col in df:
            ax.plot(df["t_video_s"], df[col], ".", ms=1.5)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("video time (s)")
    axes[0].set_title(f"{video_path.stem}: classical defect signals")
    fig.tight_layout()
    fig.savefig(out_dir / "defects.png", dpi=130)

    n_shift = int(shifts["layer_shift_flag"].sum()) if not shifts.empty else 0
    print(f"[10] {video_path.stem}: {len(df)} frames scored, "
          f"{n_shift} layer-shift flags -> {out_dir/'defects.parquet'}")        
    


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default= None)
    ap.add_argument('--video', default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for video_cfg in cfg['videos']:
        if args.video and args.video not in video_cfg["path"]:
            continue
        process_video(video_cfg, cfg)


if __name__ == "__main__":
    main()