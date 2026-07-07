import numpy as np
import torch 
from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor)
from ultralytics import SAM
import cv2

def pick_device() -> str:
    if torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'
    

class ZeroShotLabeler:
    def __init__(self, cfg: dict):
        al = cfg['autolabel']
        self.device = pick_device()
        gd_id = al['grounding_dino_model']
        self.processor = AutoProcessor.from_pretrained(gd_id) # Processor of grounding dino model
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(self.device).eval() #Grounding dino instance
        self.sam = SAM(al.get('sam_weights', 'sam2.1_s.pt'))
        self.box_threshold = al['box_threshold']
        self.text_threshold = al['text_threshold']
        self.prompts = al['prompts']
        self.phrase_to_class = {v.lower() : k for k, v in self.prompts.items()}

    @torch.no_grad()
    def detect(self, image_rgb: np.ndarray) -> list[dict]:
        """Function: Used to detect the class in frame and returns its probability"""
        text = '. '.join(self.prompts.values()) + '.'
        inputs = self.processor(images=image_rgb, text=text, return_tensors = 'pt').to(self.device)
        outputs = self.gd(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold = self.box_threshold, text_threshold = self.text_threshold, target_sizes = [image_rgb.shape[:2]]
        )[0]


        h,w = image_rgb.shape[:2]
        max_area = {"bed":0.45, "toolhead":0.15, "nozzle_tip":0.05, "printed_object":0.10}
        best: dict[str, dict] = {}
        for box, score, label in zip(results['boxes'], results['scores'], results['text_labels']):
            cls = self._match_class(label)
            if cls is None:
                continue
            x1, y1, x2, y2 = box.tolist()
            if (x2-x1) * (y2-y1) > max_area.get(cls, 1.0) * h * w:
                continue
                
            s = float(score)

            if cls not in best or s > best[cls]["score"]:
                best[cls] = {"class": cls, "score":s, "box_xyxy": box.cpu().numpy().tolist()}
        
        return list(best.values())


    def _match_class(self, phrase: str) -> str | None:
        phrase = phrase.lower().strip()
        if phrase in self.phrase_to_class:
            return self.phrase_to_class[phrase]
        
        words = set(phrase.split())
        scored = [
            (len(words & set(p.split())) / max(len(p.split()),1),c) for p, c in self.phrase_to_class.items()
        ]
        score, cls = max(scored)
        return cls if score >= 0.5 else None
    

    def segment(self, image_bgr: np.ndarray, detections: list[dict]) -> list[dict]:
        if not detections:
            return detections
        
        boxes = [d["box_xyxy"] for d in detections]
        res = self.sam(image_bgr, bboxes = boxes, verbose= False)[0]
        masks = res.masks.data.cpu().numpy() if res.masks is not None else None
        for i, det in enumerate(detections):
            if masks is not None and i < len(masks):
                det['mask'] = masks[i].astype(bool)
            else:
                det['mask'] = None
            
        return detections

def mask_to_yolo_polygon(mask: np.ndarray, max_points: int = 60) -> list[float] | None:
    m = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 20:
        return None
    eps = 0.002 * cv2.arcLength(c, True)
    c = cv2.approxPolyDP(c, eps, True).reshape(-1,2)
    if len(c) > max_points: 
        c = c[np.linspace(0, len(c) - 1, max_points).astype(int)]
    if len(c)<3:
        return None
    h,w = mask.shape
    poly = np.column_stack([c[:,0]/w,c[:,1]/h]).ravel()
    return poly.tolist()


