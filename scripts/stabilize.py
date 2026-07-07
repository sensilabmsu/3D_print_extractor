import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.config import load_config, video_output_dir
from fe.io_video import iter_frames, read_frame
from fe.stabilize import (BedTracker, StaticAnchorStabilizer, compose_affine, load_mask, warp_frame)


MOTION_SAMPLE_FRAMES = 150
MOTION_DOWNSCALE = 4
STATIC_PERCENTILE = 35   # pixels below this motion percentile count as static
DEBUG_SECONDS = 30


def bootstrap_static_mask(video_path: Path, ref_gray: np.ndarray,
                          n_frames: int, stride: int, cfg: dict,
                          out_dir: Path) -> np.ndarray:
    """Median short-baseline optical-flow magnitude -> low-motion mask.

    Dense flow between temporally adjacent frame pairs needs no long-range
    alignment: printer structure shows only residual shake (small flow)
    while the outdoor background, bed, and toolhead move fast."""
    h, w = ref_gray.shape

    def small_gray(frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=1 / MOTION_DOWNSCALE,
                          fy=1 / MOTION_DOWNSCALE, interpolation=cv2.INTER_AREA)

    sample_idxs = np.linspace(0, n_frames - stride - 2,
                              MOTION_SAMPLE_FRAMES).astype(int)
    mags = []
    cap = cv2.VideoCapture(str(video_path))
    for idx in tqdm(sample_idxs, desc="[02] motion map", unit="pair"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret1, f1 = cap.read()
        for _ in range(stride - 1):
            cap.grab()
        ret2, f2 = cap.read()
        if not (ret1 and ret2):
            continue
        flow = cv2.calcOpticalFlowFarneback(
            small_gray(f1), small_gray(f2), None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3,
            poly_n=5, poly_sigma=1.2, flags=0)
        mags.append(np.linalg.norm(flow, axis=2))
    cap.release()
    if len(mags) < 20:
        raise RuntimeError("Motion-map bootstrap failed: too few flow samples")

    motion = np.median(np.stack(mags), axis=0).astype(np.float32)
    heat = cv2.applyColorMap(
        cv2.normalize(motion, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        cv2.COLORMAP_JET)
    cv2.imwrite(str(out_dir / "motion_heatmap.jpg"), heat)

    thresh = np.percentile(motion, STATIC_PERCENTILE)
    static_small = (motion <= thresh).astype(np.uint8) * 255
    k = np.ones((7, 7), np.uint8)
    static_small = cv2.morphologyEx(static_small, cv2.MORPH_OPEN, k)
    static_small = cv2.morphologyEx(static_small, cv2.MORPH_CLOSE, k)
    static = cv2.resize(static_small, (w, h), interpolation=cv2.INTER_NEAREST)
    # keep corners off the frame border where warp padding artifacts live
    border = int(0.02 * min(h, w))
    static[:border] = static[-border:] = 0
    static[:, :border] = static[:, -border:] = 0
    cv2.imwrite(str(out_dir / "static_mask.png"), static)
    print(f"[02] auto static mask: {100 * (static > 0).mean():.1f}% of frame "
          f"(override by editing {out_dir/'static_mask.png'})")
    return static


def process_video(video_cfg: dict, cfg: dict) -> None:
    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    meta = pd.read_parquet(out_dir / "video_meta.parquet").iloc[0]
    stride = cfg["frames"]["analysis_stride"]
    reref_every = cfg["stabilize"]["reref_every"]

    ref_frame = read_frame(video_path, int(meta.ref_frame_idx))
    ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
    h, w = ref_gray.shape

    mask_path = out_dir / "static_mask.png"
    if mask_path.exists():
        static_mask = load_mask(mask_path, (h, w))
        print(f"[02] using existing static mask: {mask_path}")
    else:
        static_mask = bootstrap_static_mask(
            video_path, ref_gray, int(meta.n_frames), stride, cfg, out_dir)

    stab = StaticAnchorStabilizer(ref_gray, static_mask, cfg)
    anchor_to_ref = np.array([[1, 0, 0], [0, 1, 0]], np.float64)

    bed_roi = video_cfg.get("bed_roi") or cfg.get("bed_roi")
    bed = BedTracker(ref_gray, tuple(bed_roi)) if bed_roi else None
    if bed is None:
        print("[02] no bed_roi configured — skipping bed tracking "
              "(set videos[].bed_roi: [x, y, w, h] in config.yaml)")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    dbg_w, dbg_h = 1280, 360
    dbg = cv2.VideoWriter(str(out_dir / "debug_stab.mp4"), fourcc,
                          meta.fps / stride, (dbg_w, dbg_h))
    dbg_frames_max = int(DEBUG_SECONDS * meta.fps / stride)

    rows, processed = [], 0
    n_expected = int(meta.n_frames) // stride
    for frame_idx, frame in tqdm(iter_frames(video_path, stride=stride),
                                 total=n_expected, unit="frame",
                                 desc=f"[02] {video_path.stem}"):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        M_cur, residual, n_inl = stab.estimate(gray)
        if M_cur is not None:
            M = compose_affine(anchor_to_ref, M_cur)
        else:
            M = None

        row = {"frame_idx": frame_idx, "ok": M is not None,
               "residual_px": residual, "n_inliers": n_inl}
        if M is not None:
            row.update({f"m{i}": float(v) for i, v in enumerate(M.ravel())})
            if bed is not None or processed < dbg_frames_max:
                stab_gray = cv2.warpAffine(gray, M, (w, h),
                                           borderMode=cv2.BORDER_REPLICATE)
                if bed is not None:
                    dx, dy, score = bed.track(stab_gray)
                    row.update(bed_dx=dx, bed_dy=dy, bed_score=score)
            # re-anchor periodically so LK never tracks across minutes of drift
            if processed % reref_every == 0 and processed > 0 and n_inl > 50:
                try:
                    stab = StaticAnchorStabilizer(gray, static_mask, cfg)
                    anchor_to_ref = M
                except RuntimeError:
                    pass  # keep old anchor if re-detection fails
        rows.append(row)

        if processed < dbg_frames_max and M is not None:
            stab_bgr = warp_frame(frame, M)
            side = np.hstack([
                cv2.resize(frame, (dbg_w // 2, dbg_h)),
                cv2.resize(stab_bgr, (dbg_w // 2, dbg_h)),
            ])
            cv2.putText(side, f"raw | stabilized  f{frame_idx} "
                        f"res {residual:.2f}px", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            dbg.write(side)
        processed += 1

    dbg.release()
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "stabilization.parquet")
    ok = df["ok"].mean() * 100
    print(f"[02] {video_path.stem}: {ok:.1f}% frames stabilized, "
          f"median residual {df['residual_px'].median():.2f}px "
          f"-> {out_dir/'stabilization.parquet'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--video', default=None, help='only process video whose filename contains this string')

    args = ap.parse_args()

    cfg = load_config(args.config)
    for video_cfg in cfg['videos']:
        if args.video and args.video not in video_cfg['path']:
            continue
        process_video(video_cfg, cfg)
    
if __name__ == '__main__':
    main()