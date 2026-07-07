from pathlib import Path
import cv2 
import numpy as np
from ultralytics import YOLO

class PrintSegmenter:
    def __init__(self, cfg: dict):
        seg = cfg['segmentation']
        if not seg.get('weights'):
            raise RuntimeError ("segmentation.weights not set in config.yaml — train with scripts/04_train_seg.py first")
        self.model = YOLO(seg['weights'])
        self.classes = cfg['classes']
        self.conf = seg['conf']
        self.imgsz = seg['imgsz']
        self.max_jump = seg['max_jump_px']
        self._last_center: dict[str, np.ndarray] = {}
        self._rejects: dict[str, int] = {}

    def __call__(self, frame_bgr: np.ndarray) -> dict[str, dict]:
        res = self.model(frame_bgr, conf = self.conf, imgsz = self.imgsz, device = 'mps', verbose = False)[0]
        out: dict[str, dict] = {}

        if res.boxes is None:
            return out
        
        h, w = frame_bgr.shape[:2]

        for i in range (len(res.boxes)):
            cls = self.classes[int(res.boxes.cls[i])]
            conf = float(res.boxes.conf[i])

            if cls in out and conf <= out[cls]['conf']:
                continue

            box = res.boxes.xyxy[i].cpu().numpy()
            center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            prev = self._last_center.get(cls)       

            if prev is not None and np.linalg.norm(center - prev) > self.max_jump:
                self._rejects[cls] = self._rejects.get(cls, 0) + 1
                if self._rejects[cls] <= 5: 
                    continue

                self._last_center.pop(cls, None)

            self._rejects[cls] = 0

            mask = None
            if res.masks is not None and i < len(res.masks.data):
                m = res.masks.data[i].cpu().numpy()
                if m.shape != (h,w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = m > 0.5
            
            out[cls] = {'box_xyxy': box.tolist(), 'conf': conf, 'mask': mask}
        
        for cls, det in out.items():
            b = det['box_xyxy']
            self._last_center[cls] = np.array([(b[0] + b[2]) / 2,
                                               (b[1] + b[3]) / 2])
            
        return out
    
    def reset_tracking(self):
        self._last_center.clear()


def save_object_mask(mask: np.ndarray, box_xyxy: list, out_dir: Path, frame_idx: int) -> str:
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]

    pad = 10
    h, w = mask.shape
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = (mask[y1:y2, x1:x2] * 255).astype(np.uint8)
    name = f"obj_{frame_idx:06d}.png"
    cv2.imwrite(str(out_dir / name), crop)
    return name
