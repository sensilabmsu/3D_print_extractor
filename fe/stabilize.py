from pathlib import Path
import cv2
import numpy as np


class StaticAnchorStabilizer:
    def __init__(self, ref_gray: np.ndarray, static_mask: np.ndarray, cfg: dict):
        s = cfg['stabilize']
        self.ref_gray = ref_gray
        self.static_mask = static_mask
        self.max_corners = s['max_corners']
        self.quality = s['corner_quality']
        self.min_dist = s['corner_min_distance']
        self.lk_params = dict(
            winSize=(s["lk_win_size"], s["lk_win_size"]),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),            
        )
        self.ransac_thresh = s['ransac_thresh_px']
        self.ref_pts = self._detect(ref_gray)
        if self.ref_pts is None or len(self.ref_pts) < 20:
            raise RuntimeError(
                f"Only {0 if self.ref_pts is None else len(self.ref_pts)} corners "
                "found in static mask — mask too small or featureless"                
            )
        
    
    def _detect(self, gray: np.ndarray) -> np.ndarray | None:
        return cv2.goodFeaturesToTrack(
            gray, maxCorners=self.max_corners, qualityLevel=self.quality, minDistance=self.min_dist, mask=self.static_mask
        )
    
    def estimate(self, gray:np.ndarray) -> tuple[np.ndarray | None, float, int]:
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.ref_gray, gray, self.ref_pts, None, **self.lk_params)
        if nxt is None:
            return None, np.nan, 0
        
        good = status.ravel() == 1
        src = nxt[good].reshape(-1,2)
        dst = self.ref_pts[good].reshape(-1,2)
        if len(src) < 10:
            return None, np.nan, int(len(src))
        M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_thresh)

        if M is None:
            return None, np.nan, 0
        inl = inliers.ravel().astype(bool)

        proj = src[inl] @ M[:,:2].T + M[:,2]
        residual = float(np.sqrt(np.mean(np.sum((proj - dst[inl]) ** 2, axis=1))))


        return M, residual, int(inl.sum())
    

class BedTracker:
    def __init__(self, ref_gray_stab: np.ndarray, bed_roi: tuple[int, int, int,int]):
        x,y,w,h = bed_roi
        self.template = ref_gray_stab[y:y+h, x:x+w]
        self.ref_xy = (x,y)

        self.search_pad = (int(w * 0.5) + 40, int(h * 0.5) + 200)

    def track(self, gray_stab: np.ndarray) -> tuple[float, float, float]:
        x0, y0 = self.ref_xy
        th, tw = self.template.shape
        px, py = self.search_pad
        H, W = gray_stab.shape
        sx0, sy0 = max(0,x0 - px), max(0, y0 - py)
        sx1, sy1 = min(W, x0 + tw + px), min(H, y0 + th +py)
        search = gray_stab[sy0:sy1, sx0:sx1]
        if search.shape[0] < th or search.shape[1] < tw:
            return np.nan , np.nan, 0,0
        res = cv2.matchTemplate(search, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        mx, my = loc[0] + sx0, loc[1] + sy0
        return float(mx - x0), float(my - y0), float(score)
    
def compose_affine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A3 = np.vstack([A, [0,0,1]])
    B3 = np.vstack([B, [0,0,1]])
    return (A3 @ B3)[:2]

def warp_frame(frame: np.ndarray, M: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    return cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def load_mask(path: str | Path, shape_hw: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Mask not found: {path}")
    if mask.shape != shape_hw:
        mask = cv2.resize(mask, (shape_hw[1], shape_hw[0]),
                          interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8) * 255