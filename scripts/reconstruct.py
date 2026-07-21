
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.config import load_config, video_output_dir
from fe.layers import quad_from_row

CANVAS = 1200
MAX_FRAMES_PER_LAYER = 40

def median_silhoutte(mask_files: list[Path]) -> np.ndarray | None:
    votes = np.zeros((CANVAS, CANVAS), np.float32)
    n = 0 
    for fp in mask_files:
        crop = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if crop is None:
            continue
        ys, xs = np.where(crop > 127)
        if len(ys) < 20:
            continue
        bottom = ys.max()
        cx = int(np.median(xs))
        canvas = np.zeros((CANVAS, CANVAS), np.float32)
        dy = (CANVAS - 50) - bottom
        dx = CANVAS // 2 - cx
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < CANVAS) & (x2 >= 0) & (x2 < CANVAS)
        canvas[y2[ok], x2[ok]] = 1.0
        votes += canvas
        n += 1
    if n < 3:
        return None
    return (votes / n > 0.5).astype(np.uint8) * 255        

def process_video(video_cfg: dict, cfg: dict) -> None:
    video_path = Path(video_cfg['path'])
    out_dir = video_output_dir(cfg, video_path)
    seg = pd.read_parquet(out_dir / "segmentation.parquet")
    frames = pd.read_parquet(out_dir / "frames.parquet")
    layers = pd.read_parquet(out_dir / "layers.parquet")
    heights = pd.read_parquet(out_dir / "heights.parquet")
    lh = cfg["printer"]["layer_height_mm"]
    masks_dir = out_dir / "masks"

    seg = seg.merge(frames[["frame_idx", "is_blurry"]], on="frame_idx")
    seg = seg[~seg.is_blurry & seg["object_mask_file"].notna()]
    mask_by_frame = seg.set_index("frame_idx")["object_mask_file"]        

    mid_y = heights['bottom_y_px'].median()  # TODO: use if needed for alignment

    points = []
    widths = []

    for _, layer in layers.iterrows():
        # Get mask files for this layer
        idxs = mask_by_frame.loc[
            (mask_by_frame.index >= layer.start_frame) &
            (mask_by_frame.index <= layer.end_frame)
        ]

        if len(idxs) == 0:
            continue

        # Subsample if too many frames
        if len(idxs) > MAX_FRAMES_PER_LAYER:
            idxs = idxs.iloc[np.linspace(0, len(idxs) - 1,
                                         MAX_FRAMES_PER_LAYER).astype(int)]

        sil = median_silhoutte([masks_dir / f for f in idxs])
        if sil is None:
            continue

        contours, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue

        # Take largest contour
        c = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)

        # TODO: Replace 1.0 with real mm/pixel scale from config
        scale_mm_per_px = 1.0

        # canvas px -> mm, origin at object bottom-center, y up
        x_mm = (c[:, 0] - CANVAS / 2) * scale_mm_per_px
        y_mm = ((CANVAS - 50) - c[:, 1]) * scale_mm_per_px
        z_mm = layer.layer_idx * lh

        for xm, ym in zip(x_mm, y_mm):
            points.append([xm, z_mm, ym])

        # Width calculation
        ys_, xs_ = np.where(sil > 0)
        if len(xs_) > 0:
            widths.append({
                "layer_idx": int(layer.layer_idx),
                "height_mm": float(layer.height_mm),
                "width_mm": float((xs_.max() - xs_.min()) * scale_mm_per_px),
                "n_frames": int(len(idxs))
            })

    if not points:
        print(f"[09] {video_path.stem}: no layer silhouettes produced")
        return

    cloud = trimesh.PointCloud(np.array(points))
    ply_path = out_dir / "profile_stack.ply"
    cloud.export(str(ply_path))
    
    pd.DataFrame(widths).to_csv(out_dir / "layer_widths.csv", index=False)
    
    print(f"[09] {video_path.stem}: {len(points):,} points over "
          f"{len(widths)} layers -> {ply_path}")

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