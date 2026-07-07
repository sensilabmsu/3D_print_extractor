import argparse
import os
import cv2
import random
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
from tqdm import tqdm

os.environ.setdefault("PYTHON_ENABLE_MPS_FALLBACK",'1')

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from fe.autolabel import ZeroShotLabeler, mask_to_yolo_polygon
from fe.config import load_config, video_output_dir


CLASS_COLORS = {
    'bed':(255, 180, 0),
    'toolhead':(0,200,255),
    'nozzle_tip':(0,0,255),
    'printed_object':(0,255,0)
}

def pool_frames(cfg:dict) -> list[Path]:
    frames=[]
    for vid_cfg in cfg['videos']:
        pool = video_output_dir(cfg,vid_cfg['path'])/'label_pool'
        frames.extend(pool.glob('*jpg'))

    if not frames:
        sys.exit('[03] no label-pool frames found — run 01_extract_frames first')
    return frames

def overlay(img: np.ndarray, dets: list[dict]) -> np.ndarray:
    out = img.copy()
    for d in dets:
        color = CLASS_COLORS.get(d['class'], (255, 255, 255))
        x1, y1, x2, y2 = map(int, d['box_xyxy'])
        if d.get('mask') is not None:
            m = d['mask']
            if m.shape != img.shape[:2]:
                m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            out[m] = (0.55 * out[m] + 0.45 * np.array(color)).astype(np.uint8)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        cv2.putText(out, f"{d['class']}",(x1, max(y1 - 8, 20)),cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--pilot', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)  
    classes = cfg['classes']

    frames = pool_frames(cfg)
    random.Random(args.seed).shuffle(frames)
    n = args.pilot if args.pilot else min(cfg['autolabel']['n_frames'], len(frames))

    frames = frames[:n]

    out_root = cfg['output_dir']/('autolabel_pilot' if args.pilot else 'autolabel')
    img_dir, lbl_dir, dbg_dir = (out_root/'images', out_root/'labels', out_root/'overlays')
    for d in (img_dir, lbl_dir, dbg_dir):
        d.mkdir(parents = True, exist_ok = True)
    
    print(f'Loading Models')
    labeler = ZeroShotLabeler(cfg)
    print(f'Device {labeler.device}. Labeling {len(frames)} frames')

    hits = Counter()
    for fp in tqdm(frames, unit='frame'):
        img = cv2.imread(str(fp))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        dets = labeler.detect(rgb)
        dets = labeler.segment(img, dets)

        for d in dets:
            hits[d['class']]+=1
        
        cv2.imwrite(str(dbg_dir/fp.name), overlay(img, dets), [cv2.IMWRITE_JPEG_QUALITY, 85])

        if args.pilot:
            continue
            
        lines = []
        for d in dets:
            if d.get('mask') is None:
                continue
            m = d['mask']
            if m.shape != img.shape[:2]:
                m= cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            
            poly = mask_to_yolo_polygon(m)

            if poly is None:
                continue

            cls_id = classes.index(d['class'])
            lines.append(f'{cls_id} ' + ' '.join(f'{v:.5f}' for v in poly))
        (lbl_dir / (fp.stem + '.txt')).write_text('\n'.join(lines))
        os.link(fp, img_dir / fp.name) if not (img_dir / fp.name).exists() else None

    print(f'\n detection rate over {len(frames)} frames:')
    for c in classes:
        rate = 100 * hits[c] / len(frames)
        print(f" {c:16s} {hits[c]:4d} ({rate: .0f}%)")
    
    if not args.pilot:
        with open(out_root/'data.yaml', 'w') as f:
            yaml.safe_dump({
                "path": str(out_root), "train": "images", "val": "images",
                "names": {i: c for i, c in enumerate(classes)},
            }, f)
        print(f"YOLO-seg dataset -> {out_root} "
              "(upload to Roboflow for correction)")    


if __name__ == '__main__':
    main()       




