import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.calibrate import Calibration, homography_from_corners, mm_per_px_at
from fe.config import load_config, video_output_dir

clicks: list[tuple[int, int]] = []


def on_mouse(event, x,y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicks.append((x,y))
        print(f" point {len(clicks)}: ({x}, {y})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=None)
    ap.add_argument('--video', required=True)
    ap.add_argument("--corners", type=float, nargs=8, default=None,
                    help="FL FR BR BL corner px coords (x y x y x y x y)")
    ap.add_argument("--check-mm", type=float, default=None,
                    help="known width in mm for the 2-point cross-check")
    args = ap.parse_args()
    cfg = load_config(args.config)

    video_cfg = next(v for v in cfg['videos'] if args.video in v['path'])
    out_dir = video_output_dir(cfg, video_cfg['path'])
    ref = cv2.imread(str(out_dir/ 'reference.jpg'))    

    if ref is None:
        sys.exit("Missing reference.jpg. Run exreact_frames first")

    if args.corners:
        corners = np.array(args.corners).reshape(4,2)

    else:
        print("Click 4 bed corners: FRONT-LEFT, FRONT-RIGHT, BACK-RIGHT, BACK-LEFT. Then any key ")

        disp = ref.copy()
        scale = 1800 / disp.shape[1]
        disp = cv2.resize(disp, None, fx = scale, fy = scale)
        cv2.namedWindow('calibrate')
        cv2.setMouseCallback('calibrate', on_mouse)
        while True:
            view = disp.copy()
            for i, (x, y) in enumerate(clicks):
                cv2.circle(view, (x, y), 6, (0, 0, 255), -1)
                cv2.putText(view, str(i + 1), (x + 8, y), 1, 1.5, (0, 0, 255), 2)
            cv2.imshow("calibrate", view)
            if cv2.waitKey(30) != -1 and len(clicks) >= 4:
                break
        cv2.destroyAllWindows()
        corners = np.array(clicks[:4], np.float64) / scale
        extra = [np.array(c, np.float64) / scale for c in clicks[4:6]]

    bed_mm = cfg['printer']['bed_size_mm']
    H = homography_from_corners(corners, bed_mm)
    data = {
        "video": Path(video_cfg["path"]).name,
        "bed_size_mm": bed_mm,
        "corners_px": corners.tolist(),
        "homography": H.tolist(),
        **mm_per_px_at(corners, bed_mm),        
    }

    calib = Calibration(data)
    calib.save(out_dir / "calibration.json")
    print(f"[06] mm/px front edge: {data['mm_per_px_front']:.4f}, "
          f"back edge: {data['mm_per_px_back']:.4f}")

    if args.check_mm and not args.corners and len(clicks) >= 6:
        p1, p2 = extra
        d_px = np.linalg.norm(p2 - p1)
        s = calib.mm_per_px((p1[1] + p2[1]) / 2)
        est = d_px * s
        err = 100 * abs(est - args.check_mm) / args.check_mm
        print(f"[06] cross-check: measured {est:.1f} mm vs known "
              f"{args.check_mm:.1f} mm ({err:.1f}% off "
              f"{'OK' if err <= 5 else '— REVIEW CALIBRATION'})")
    print(f"[06] saved -> {out_dir/'calibration.json'}")


if __name__ == "__main__":
    main()    
