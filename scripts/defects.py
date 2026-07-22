"""[10] Measure per-frame defect signals for one or more videos.

This stage only *measures*; it does not decide what is a defect. It walks the
video once and writes one row per analysed frame to defect_signals.parquet.

Deciding which excursions are real defects, timestamping them, and reporting
them is scripts/defect_report.py [13] — kept separate because this stage is
slow (it decodes video) while threshold tuning needs to be instant.

    python scripts/defects.py --video 3.54pm
    python scripts/defects.py --video 3.54pm --no-video   # skip stringing, ~50x faster
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.config import load_config, video_output_dir
from fe.defects import side_edge_wobble, stringing_score, top_edge_roughness
from fe.io_video import iter_frames
from fe.stabilize import warp_frame


def mask_signals(masks_dir: Path, seg: pd.DataFrame, dcfg: dict) -> pd.DataFrame:
    """Signals that need only the saved mask crops — no video decode."""
    rows = []
    for _, r in tqdm(seg.iterrows(), total=len(seg), unit="mask",
                     desc="  mask signals"):
        if not isinstance(r.get("object_mask_file"), str):
            continue
        crop = cv2.imread(str(masks_dir / r.object_mask_file),
                          cv2.IMREAD_GRAYSCALE)
        if crop is None:
            continue
        rows.append({
            "frame_idx": int(r.frame_idx),
            "roughness_px": top_edge_roughness(crop, dcfg["roughness_highpass_px"]),
            "wobble_px": side_edge_wobble(crop, dcfg["roughness_highpass_px"]),
        })
    return pd.DataFrame(rows)


def stringing_signal(video_path: Path, seg: pd.DataFrame, heights: pd.DataFrame,
                     stab: pd.DataFrame, stride: int, band_px: int) -> pd.DataFrame:
    """Edge density above the object — the one signal that needs real pixels."""
    seg_i = seg.set_index("frame_idx")
    h_i = heights.set_index("frame_idx")
    rows = []
    for frame_idx, frame in tqdm(iter_frames(video_path, stride=stride),
                                 total=len(seg), unit="frame",
                                 desc="  stringing"):
        if frame_idx not in seg_i.index or frame_idx not in h_i.index:
            continue
        s = stab.loc[frame_idx] if frame_idx in stab.index else None
        if s is None or not s["ok"]:
            continue
        r, hh = seg_i.loc[frame_idx], h_i.loc[frame_idx]
        gray = cv2.cvtColor(
            warp_frame(frame, np.array([[s.m0, s.m1, s.m2],
                                        [s.m3, s.m4, s.m5]])),
            cv2.COLOR_BGR2GRAY)
        rows.append({
            "frame_idx": int(frame_idx),
            "stringing": stringing_score(gray, hh.top_y_px,
                                         r.printed_object_x1,
                                         r.printed_object_x2, band_px),
        })
    return pd.DataFrame(rows)


def process_video(video_cfg: dict, cfg: dict, use_video: bool) -> None:
    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    stem = video_path.stem
    print(f"[10] {stem}: measuring defect signals")

    seg = pd.read_parquet(out_dir / "segmentation.parquet")
    frames = pd.read_parquet(out_dir / "frames.parquet")
    heights = pd.read_parquet(out_dir / "heights.parquet")
    layers = pd.read_parquet(out_dir / "layers.parquet")
    stab = pd.read_parquet(out_dir / "stabilization.parquet").set_index("frame_idx")
    dcfg = cfg["defects"]

    # start from every analysed frame so gaps stay visible as gaps
    sig = frames[["frame_idx", "t_video_s", "is_blurry"]].copy()

    keep = [c for c in ("printed_object_area_px", "printed_object_conf",
                        "printed_object_x1", "printed_object_x2",
                        "object_mask_file") if c in seg.columns]
    sig = sig.merge(seg[["frame_idx"] + keep], on="frame_idx", how="left")
    sig = sig.rename(columns={"printed_object_area_px": "area_px",
                              "printed_object_conf": "object_conf"})

    h_cols = [c for c in ("height_mm", "width_mm", "centroid_x_px", "mm_per_px",
                          "top_y_px", "bottom_y_px") if c in heights.columns]
    sig = sig.merge(heights[["frame_idx"] + h_cols], on="frame_idx", how="left")

    sig["layer_idx"] = np.nan
    for _, l in layers.iterrows():
        sig.loc[sig.frame_idx.between(l.start_frame, l.end_frame),
                "layer_idx"] = l.layer_idx

    sig = sig.merge(mask_signals(out_dir / "masks", seg, dcfg),
                    on="frame_idx", how="left")

    if use_video:
        sig = sig.merge(
            stringing_signal(video_path, seg, heights, stab,
                             cfg["frames"]["analysis_stride"],
                             dcfg["stringing_band_px"]),
            on="frame_idx", how="left")
    else:
        sig["stringing"] = np.nan
        print("  --no-video: stringing skipped")

    # a blurry frame's edge measurements are meaningless
    for col in ("roughness_px", "wobble_px", "stringing"):
        if col in sig.columns:
            sig.loc[sig["is_blurry"].fillna(False), col] = np.nan

    # The gap is only a real measurement when the nozzle TIP was segmented.
    # scripts/nozzle_gap.py falls back to the bottom of the whole toolhead box,
    # which sits tens of mm above the tip and yields a meaningless "gap".
    gap_path = out_dir / "nozzle_gap.parquet"
    tip_rate = (seg["nozzle_tip_conf"].notna().mean()
                if "nozzle_tip_conf" in seg.columns else 0.0)
    if gap_path.exists() and tip_rate >= 0.10:
        gap = pd.read_parquet(gap_path)
        cols = [c for c in ("gap_mm_smooth", "measuring") if c in gap.columns]
        sig = sig.merge(gap[["frame_idx"] + cols], on="frame_idx", how="left")
        sig = sig.rename(columns={"gap_mm_smooth": "gap_mm"})
    elif gap_path.exists():
        print(f"  nozzle_tip detected in {tip_rate * 100:.0f}% of frames — gap "
              "defects disabled (toolhead-box fallback is not a real gap)")
    else:
        print("  no nozzle_gap.parquet — run scripts/nozzle_gap.py for gap defects")

    sig.to_parquet(out_dir / "defect_signals.parquet")

    measured = {c: f"{sig[c].notna().mean() * 100:4.0f}%"
                for c in ("height_mm", "area_px", "roughness_px", "wobble_px",
                          "stringing", "gap_mm") if c in sig.columns}
    print(f"  {len(sig)} frames -> {out_dir / 'defect_signals.parquet'}")
    print("  coverage: " + "  ".join(f"{k} {v}" for k, v in measured.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--no-video", action="store_true",
                    help="skip the signal that needs a video decode (stringing)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for video_cfg in cfg["videos"]:
        if args.video and args.video not in video_cfg["path"]:
            continue
        try:
            process_video(video_cfg, cfg, use_video=not args.no_video)
        except FileNotFoundError as e:
            print(f"  skipped {Path(video_cfg['path']).stem}: {e}")


if __name__ == "__main__":
    main()
