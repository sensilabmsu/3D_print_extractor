import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.calibrate import Calibration, FrameScale, fit_scale_model
from fe.config import load_config, video_output_dir
from fe.layers import detect_layer_steps, height_series


def process_video(video_cfg: dict, cfg: dict) -> None:
    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    seg = pd.read_parquet(out_dir / "segmentation.parquet")
    frames = pd.read_parquet(out_dir / "frames.parquet")
    meta = pd.read_parquet(out_dir / "video_meta.parquet").iloc[0]
    calib_path = out_dir / "calibration.json"
    fallback = Calibration.load(calib_path) if calib_path.exists() else None
    scale = FrameScale(cfg["printer"]["bed_size_mm"], fallback)
    lh = cfg["printer"]["layer_height_mm"]

    seg = seg.merge(frames[["frame_idx", "t_video_s", "is_blurry"]], on="frame_idx")
    seg = seg[~seg.is_blurry]

    # pooled global mm/px(row) beats per-frame quads, which are often half-bed
    # fits when the plate is occluded (~2x scale inflation)
    scale_model = fit_scale_model(seg, cfg["printer"]["bed_size_mm"])
    print(f"[08] {video_path.stem}: scale source = "
          f"{'pooled bed quads (global)' if scale_model else 'per-frame quads'}")

    heights = height_series(seg, out_dir / "masks", scale, scale_model)
    if heights.empty:
        print(f"[08] {video_path.stem}: no object masks — run 05_run_seg first")
        return
    heights = heights.merge(frames[["frame_idx", "t_video_s"]], on="frame_idx")
    heights.to_parquet(out_dir / "heights.parquet")

    fps_eff = meta.fps / cfg["frames"]["analysis_stride"]
    layers = detect_layer_steps(heights, lh, fps_eff)
    layers.to_parquet(out_dir / "layers.parquet")

    final_h = heights["height_mm"].rolling(31, center=True,
                                           min_periods=5).median().max()
    expected = final_h / lh
    print(f"[08] {video_path.stem}: final height {final_h:.1f} mm -> "
          f"~{expected:.0f} layers expected, {layers['layer_idx'].nunique()} "
          f"detected ({len(layers)} segments)")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(heights["t_video_s"], heights["height_mm"], ".", ms=1.5, alpha=0.4,
            label="raw height")
    sm = heights["height_mm"].rolling(15, center=True, min_periods=5).median()
    ax.plot(heights["t_video_s"], sm, "-", lw=1, label="filtered")
    t_by_frame = heights.set_index("frame_idx")["t_video_s"]
    for _, l in layers.iterrows():
        if l.start_frame in t_by_frame.index:
            ax.axvline(t_by_frame[l.start_frame], color="r", lw=0.4, alpha=0.5)
    ax.set(xlabel="video time (s)", ylabel="object height (mm)",
           title=f"{video_path.stem}: height staircase, red = layer steps")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "layers.png", dpi=130)     



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--video', default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    for video_cfg in cfg["videos"]:
        if args.video and args.video not in video_cfg["path"]:
            continue
        process_video(video_cfg, cfg)


if __name__ == "__main__":
    main()