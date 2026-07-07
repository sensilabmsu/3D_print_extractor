from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2 
import numpy as np

@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    n_frames: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps
    

def probe(video_path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    info = VideoInfo(
        path = Path(video_path),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps = cap.get(cv2.CAP_PROP_FPS),
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    )
    cap.release()
    return info

def iter_frames(
        video_path: str | Path,
        stride: int = 1,
        start: int = 0,
        end: int | None = None
        ) -> Iterator[tuple[int, np.ndarray]]:
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    idx = start

    try:
        while True:
            if end is not None and idx >= end:
                break
            if (idx - start) % stride == 0:
                ret, frame = cap.read()
                if not ret:
                    break

                yield idx, frame

            else:
                if not cap.grab():
                    break

            idx+= 1

    finally:
        cap.release()


def read_frame(video_path: str | Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError(f"Cannot read frame {frame_idx} from {video_path}")
    return frame


def blur_score(frame_bgr: np.ndarray, downscale: int = 4) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if downscale > 1:
        gray = cv2.resize(gray, None, fx = 1 / downscale, fy = 1/downscale, interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())