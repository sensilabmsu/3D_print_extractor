import argparse
import sys
from pathlib import Path
import cv2
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.config import load_config, video_output_dir
from fe.io_video import blur_score, iter_frames, probe

def process_video(video_cfg: dict, cfg: dict) -> None:
    video_path = Path(video_cfg.get('path'))
    out_dir = video_output_dir(cfg, video_path)
    pool_dir = out_dir/ 'label_pool'
    pool_dir.mkdir(exist_ok=True)


    info = probe(video_path)
    stride = cfg['frames']['analysis_stride']
    label_stride = cfg['frames']['label_stride']
    quality = [cv2.IMWRITE_JPEG_QUALITY, cfg['frames']['jpeg_quality']]

    print(f"[01] {video_path.name}: {info.width}x{info.height} "
        f"@ {info.fps:.2f}fps, {info.n_frames} frames "
        f"({info.duration_s:.0f}s), analysis stride {stride}")
    

    rows = []
    best_ref = (None, -1.0)
    n_expected = info.n_frames // stride

    for frame_idx, frame in tqdm(iter_frames(info.path, stride), total= n_expected, unit='frames'):
        b = blur_score(frame)
        rows.append({
            'frame_idx': frame_idx,
            't_video_s': frame_idx / info.fps,
            'blur_score': b
        })

        if frame_idx < info.fps * 30 and b > best_ref[1]:
            best_ref = (frame_idx, b)
            cv2.imwrite(str(out_dir / 'reference.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, 98])

        if frame_idx % label_stride == 0:
            cv2.imwrite(str(pool_dir / f"{video_path.stem}_{frame_idx:06d}.jpg"), frame, quality)
    
    df = pd.DataFrame(rows)
    thresh = df['blur_score'].quantile(cfg['frames']['blur_drop_quantile'])
    df['is_blurry'] = df['blur_score'] < thresh
    df.attrs.update(fps = info.fps, ref_frame_idx = best_ref[0])
    df.to_parquet(out_dir/"frames.parquet")

    meta = pd.DataFrame([{
    "video": video_path.name, "fps": info.fps, "n_frames": info.n_frames,
    "width": info.width, "height": info.height,
    "ref_frame_idx": best_ref[0], "blur_threshold": thresh,
    "start_time_utc": video_cfg.get("start_time_utc", ""),
    }])

    meta.to_parquet(out_dir/'video_meta.parquet')
    print(f"[01] wrote {len(df)} rows -> {out_dir/'frames.parquet'}; "
          f"label pool: {len(list(pool_dir.glob('*.jpg')))} frames; "
          f"reference frame: {best_ref[0]} (blur {best_ref[1]:.0f})")
    

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default = None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    for video_cfg in cfg['videos']:
        process_video(video_cfg, cfg)
        
if __name__ == '__main__':
    main()