
import argparse
import sys
from pathlib import Path
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="path to dataset data.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--resume", action="store_true",
                    help="resume interrupted run from last.pt (data/epochs/imgsz come from the checkpoint)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    
    if args.resume:
        last = Path(cfg["models_dir"]) / "yolo11s-seg-print" / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"[04] nothing to resume: {last} not found")
        model = YOLO(last)
        results = model.train(resume=True)
    else:
        if not args.data:
            ap.error("--data is required (or pass --resume)")
        model = YOLO(args.model)
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz or cfg["segmentation"]["imgsz"],
            device="mps",
            batch=4,                 # 4K-crop friendly on 16-24GB unified memory
            project=str(cfg["models_dir"]),
            name="yolo11s-seg-print",
            exist_ok=True,
            patience=25,
            degrees=3, translate=0.05, scale=0.15, fliplr=0.0,  # keep geometry plausible
        )
    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n[04] done. Set in config.yaml:\n  segmentation:\n    weights: \"{best}\"")


if __name__ == "__main__":
    main()
