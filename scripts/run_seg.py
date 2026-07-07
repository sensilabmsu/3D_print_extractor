import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fe.calibrate import fit_bed_quad
from fe.config import load_config, video_output_dir
from fe.io_video import iter_frames
from fe.segment import PrintSegmenter, save_object_mask 
from fe.stabilize import warp_frame



def process_video(video_cfg: dict, cfg:dict, segmenter: PrintSegmenter) -> None:
    video_path = Path(video_cfg['path'])
    out_dir = video_output_dir(cfg, video_path)
    masks_dir = out_dir / 'masks'
    masks_dir.mkdir(exist_ok=True)

    stab = pd.read_parquet(out_dir / 'stabilization.parquet').set_index('frame_idx')
    stride = cfg['frames']['analysis_stride']
    meta = pd.read_parquet(out_dir / 'video_meta.parquet').iloc[0]

    segmenter.reset_tracking()
    rows = []
    n_expected = int(meta.n_frames) // stride
    for frame_idx, frame in tqdm(iter_frames(video_path, stride=stride), total=n_expected, unit = 'frame', desc=f'{video_path.stem}'):
        row: dict = {'frame_idx': frame_idx}
        s = stab.loc[frame_idx] if frame_idx in stab.index else None
        if s is not None and s['ok']:
            M = np.array([[s.m0, s.m1, s.m2], [s.m3, s.m4, s.m5]])
            frame = warp_frame(frame, M)
            row['stabilized'] = True
        else:
            row['stabilized'] = False
        
        dets = segmenter(frame)
        for cls, det in dets.items():
            x1, y1, x2, y2 = det['box_xyxy']
            row[f'{cls}_x1'], row[f'{cls}_y1'] = x1, y1
            row[f'{cls}_x2'], row[f'{cls}_y2'] = x2, y2
            row[f'{cls}_conf'] = det['conf']
            if det['mask'] is not None:
                row[f'{cls}_area_px'] = int(det['mask'].sum())
                if cls == 'printed_object':
                    row['object_mask_file'] = save_object_mask(det['mask'], det['box_xyxy'], masks_dir, frame_idx)
                elif cls == 'bed':
                    quad = fit_bed_quad(det["mask"])
                    if quad is not None:
                        for qi, (qx, qy) in enumerate(quad):
                            row[f"bed_q{qi}x"], row[f"bed_q{qi}y"] = qx, qy
        
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_parquet(out_dir/'segmentation.parquet')
    det_rate = df.filter(like='_conf').notna().mean()*100
    print(f"{video_path.stem}: wrote {len(df)} rows")
    for col, rate in det_rate.items():
        print(f"  {col.replace('_conf',''):16s} detected in {rate:.0f}% of frames")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--video', default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    segmenter = PrintSegmenter(cfg)
    for video_cfg in cfg['videos']:
        if args.video and args.video not in video_cfg['path']:
            continue
        
        process_video(video_cfg, cfg, segmenter)

if __name__ == "__main__":
    main()
