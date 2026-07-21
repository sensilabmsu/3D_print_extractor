"""[12] Solidify: build a watertight 2.5D solid of the printed object.

Consumes the per-video outputs of run_seg (segmentation.parquet + masks/) and
turns the trained YOLO printed_object masks into a metric frontal silhouette,
then into a rounded-depth solid:

  1. robust global mm/px(row) model from the bed quads (bed-slinger: the
     scale changes as the bed moves toward/away from the camera)
  2. select completed-object frames: confident, sharp, stabilized, not
     occluded by the toolhead/nozzle, at the height plateau of the print
  3. paste each mask crop back to full-frame pixels, normalize onto a common
     0.2 mm/cell grid anchored at the object's base center, majority-vote
  4. give every silhouette row an elliptical depth cross-section equal to its
     visible width, then marching-cubes the voxel volume into a mesh

Outputs in output/<stem>/: solid_approx.ply/.obj (mm), solid_silhouette.png,
heightmap.png, heightmap.npy.
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fe.calibrate import FrameScale, mm_per_px_at
from fe.config import load_config, video_output_dir
from fe.layers import quad_from_row

MASK_PAD = 10          # must equal pad in fe/segment.py:save_object_mask
GRID_MM = 0.2          # metric grid pitch = layer height
CANVAS_MM = 64.0       # silhouette canvas extent
BASE_ROW_OFF = 8       # grid rows kept below the object base
CONF_MIN = 0.50
MIN_MASK_PX = 200
OCCL_MAX_FRAC = 0.05   # toolhead/nozzle box overlap over object box
HEIGHT_PLATEAU = 0.95  # keep frames at >= 95% of the P95 object height
MIN_FRAMES = 8
MAX_FRAMES = 150
VOTE_THR = 0.5
ALIGN_MAX_PX = 10      # +-2 mm x-shift refinement on the grid
MIN_QUAD_SAMPLES = 10
LEGACY_MM_PER_PX = 0.15  # grid pitch of legacy masks_cache.npz / 900px PNGs
MIN_CACHE_FRAMES = 8
FRESH_SAMPLES = 140    # frames sampled from the video in --fresh mode
FRESH_CONF_RELAX = 0.35  # fallback conf when too few frames pass CONF_MIN

QUAD_COLS = [f"bed_q{i}{a}" for i in range(4) for a in "xy"]


# ---------------------------------------------------------------- loading

def load_stage_outputs(out_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    seg = pd.read_parquet(out_dir / "segmentation.parquet")
    frames = pd.read_parquet(out_dir / "frames.parquet")
    seg = seg.merge(frames[["frame_idx", "blur_score", "is_blurry"]],
                    on="frame_idx", how="left")
    meta = pd.read_parquet(out_dir / "video_meta.parquet").iloc[0]
    return seg, meta


def verify_class_sanity(seg: pd.DataFrame) -> None:
    """Refuse to run on parquets produced with the old swapped class order
    (toolhead was labeled printed_object, so every saved mask is the
    toolhead)."""
    stale_msg = (
        "segmentation.parquet looks like it was produced with the old swapped "
        "class order in config.yaml (printed_object <-> toolhead). Fix the "
        "classes list to match best.pt (bed, nozzle_tip, printed_object, "
        "toolhead) and re-run scripts/run_seg.py for this video."
    )
    if "printed_object_conf" not in seg.columns:
        raise RuntimeError("no printed_object detections in segmentation.parquet")
    if "toolhead_conf" not in seg.columns:
        raise RuntimeError(stale_msg)

    # object base must sit on the bed plane, near the bed's back edge or
    # below it in the image; the toolhead floats well above the plane
    need = ["printed_object_y2", "bed_q2y", "bed_q3y"]
    if all(c in seg.columns for c in need):
        have = seg.dropna(subset=need)
        if len(have) >= 20:
            back_y = np.median((have["bed_q2y"] + have["bed_q3y"]) / 2)
            obj_y2 = np.median(have["printed_object_y2"])
            if obj_y2 < back_y - 40:
                raise RuntimeError(stale_msg)


# ---------------------------------------------------------------- scale

def fit_scale_from_quads(quads: list[np.ndarray], bed_size_mm: float):
    """Robust global mm_per_px(y) from pooled trusted bed quads. For a
    ground plane 1/(mm/px) is linear in the image row, so fit that with MAD
    outlier rejection."""
    fs = FrameScale(bed_size_mm)
    ys, ss = [], []
    for quad in quads:
        if quad is None or not fs.update(quad):
            continue
        d = mm_per_px_at(quad, bed_size_mm)
        ys += [d["front_edge_y_px"], d["back_edge_y_px"]]
        ss += [d["mm_per_px_front"], d["mm_per_px_back"]]
    if len(ss) < MIN_QUAD_SAMPLES:
        return None

    y = np.array(ys)
    u = 1.0 / np.array(ss)  # px per mm, linear in y on a ground plane
    keep = np.ones(len(y), bool)
    coef = np.polyfit(y, u, 1)
    for _ in range(3):
        resid = np.abs(u - np.polyval(coef, y))
        mad = np.median(resid[keep]) + 1e-9
        keep = resid <= 3.0 * 1.4826 * mad
        if keep.sum() < 2:
            break
        coef = np.polyfit(y[keep], u[keep], 1)

    def scale_fn(y_px: float) -> float | None:
        upx = np.polyval(coef, y_px)
        return float(1.0 / upx) if upx > 1e-6 else None

    return scale_fn


def fit_scale_model(seg: pd.DataFrame, bed_size_mm: float):
    """Global mm_per_px(y) from every bed quad stored in the parquet."""
    if not all(c in seg.columns for c in QUAD_COLS):
        return None
    quads = [quad_from_row(r)
             for _, r in seg.dropna(subset=QUAD_COLS).iterrows()]
    return fit_scale_from_quads(quads, bed_size_mm)


def scale_for_row(row, fs: FrameScale, scale_model) -> float | None:
    """mm/px at the object's base row. The pooled global model wins: the bed
    plane is fixed in the stabilized reference so scale is a static function
    of the image row, while single-frame quads are often half-bed fits when
    the toolhead or the grown object occludes part of the plate."""
    y_ref = float(row["printed_object_y2"])
    if scale_model is not None:
        return scale_model(y_ref)
    quad = quad_from_row(row)
    if quad is not None and fs.update(quad):
        return fs.mm_per_px(y_ref)
    return None


# ---------------------------------------------------------------- selection

def box_overlap_frac(a, b) -> float:
    """Intersection area over area of box a; 0 when b is absent."""
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in b):
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def _box(row, cls: str):
    return [row.get(f"{cls}_{k}", np.nan) for k in ("x1", "y1", "x2", "y2")]


def select_frames(seg: pd.DataFrame, bed_size_mm: float, scale_model) -> pd.DataFrame:
    """Confident, sharp, stabilized, unoccluded frames at the height plateau,
    with a per-frame mm/px scale attached."""
    fs = FrameScale(bed_size_mm)
    cands = []
    for _, row in seg.iterrows():
        if not isinstance(row.get("object_mask_file"), str):
            continue
        if not (row.get("printed_object_conf", 0) >= CONF_MIN):
            continue
        if not (row.get("printed_object_area_px", 0) >= MIN_MASK_PX):
            continue
        if not row.get("stabilized", False):
            continue
        if bool(row.get("is_blurry", False)):
            continue
        obj = _box(row, "printed_object")
        if (box_overlap_frac(obj, _box(row, "toolhead")) > OCCL_MAX_FRAC
                or box_overlap_frac(obj, _box(row, "nozzle_tip")) > OCCL_MAX_FRAC):
            continue
        s = scale_for_row(row, fs, scale_model)
        if s is None or s <= 0:
            continue
        cands.append({
            "frame_idx": int(row["frame_idx"]),
            "object_mask_file": row["object_mask_file"],
            "box": obj,
            "s_mm": float(s),
            "h_mm": float((obj[3] - obj[1]) * s),
        })
    cand = pd.DataFrame(cands)
    if cand.empty:
        return cand

    h95 = np.percentile(cand["h_mm"], 95)
    used = cand[cand["h_mm"] >= HEIGHT_PLATEAU * h95]
    if len(used) < MIN_FRAMES:  # relax: top quartile of heights
        used = cand[cand["h_mm"] >= np.percentile(cand["h_mm"], 75)]
    if len(used) > MAX_FRAMES:
        idx = np.linspace(0, len(used) - 1, MAX_FRAMES).round().astype(int)
        used = used.iloc[np.unique(idx)]
    return used.reset_index(drop=True)


# ---------------------------------------------------------------- silhouette

GRID_N = int(CANVAS_MM / GRID_MM)
BASE_ROW = GRID_N - 1 - BASE_ROW_OFF


def mask_pixels_fullframe(crop_path: Path, box_xyxy, frame_w: int, frame_h: int):
    """Exact inverse of fe.segment.save_object_mask: paste the padded crop
    back into full-frame pixel coordinates."""
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    x1, y1 = max(0, x1 - MASK_PAD), max(0, y1 - MASK_PAD)
    x2, y2 = min(frame_w, x2 + MASK_PAD), min(frame_h, y2 + MASK_PAD)
    crop = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
    if crop is None or crop.shape != (y2 - y1, x2 - x1):
        return None
    ys, xs = np.where(crop > 127)
    if len(ys) < 20:
        return None
    return ys + y1, xs + x1


def frame_silhouette(ys: np.ndarray, xs: np.ndarray, s: float) -> np.ndarray | None:
    """One frame's mask on the common metric grid, anchored at base center."""
    y_base = np.percentile(ys, 99)
    bottom = ys >= y_base - 2.0 / s  # bottom ~2 mm: stable anchor as the
    cx = np.median(xs[bottom])       # object grows only at the top
    gx = np.round((xs - cx) * s / GRID_MM).astype(int) + GRID_N // 2
    gy = BASE_ROW - np.round((y_base - ys) * s / GRID_MM).astype(int)
    ok = (gx >= 0) & (gx < GRID_N) & (gy >= 0) & (gy < GRID_N)
    if ok.sum() < 20:
        return None
    sil = np.zeros((GRID_N, GRID_N), np.uint8)
    sil[gy[ok], gx[ok]] = 1
    return cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def shift_x(img: np.ndarray, dx: int) -> np.ndarray:
    out = np.roll(img, dx, axis=1)
    if dx > 0:
        out[:, :dx] = 0
    elif dx < 0:
        out[:, dx:] = 0
    return out


def refine_shift(sil: np.ndarray, votes: np.ndarray, n: int) -> int:
    """Small horizontal alignment against the running majority silhouette."""
    if n < 5:
        return 0
    ref = votes / n > VOTE_THR
    if not ref.any():
        return 0
    best_dx, best_iou = 0, -1.0
    for dx in range(-ALIGN_MAX_PX, ALIGN_MAX_PX + 1):
        cand = shift_x(sil, dx).astype(bool)
        union = np.logical_or(cand, ref).sum()
        iou = np.logical_and(cand, ref).sum() / union if union else 0.0
        if iou > best_iou:
            best_iou, best_dx = iou, dx
    return best_dx


def accumulate(used: pd.DataFrame, masks_dir: Path,
               frame_w: int, frame_h: int) -> tuple[np.ndarray | None, int]:
    votes = np.zeros((GRID_N, GRID_N), np.float32)
    n = 0
    for _, r in used.iterrows():
        px = mask_pixels_fullframe(masks_dir / r["object_mask_file"],
                                   r["box"], frame_w, frame_h)
        if px is None:
            continue
        sil = frame_silhouette(px[0], px[1], r["s_mm"])
        if sil is None:
            continue
        votes += shift_x(sil, refine_shift(sil, votes, n)).astype(np.float32)
        n += 1
    if n < MIN_FRAMES:
        return None, n
    return (votes / n > VOTE_THR).astype(np.uint8), n


def clean_silhouette(sil: np.ndarray) -> np.ndarray:
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8),
                           iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(sil, connectivity=8)
    if n <= 1:
        return np.zeros_like(sil)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sil = (labels == keep).astype(np.uint8)
    if sil[0, 0] == 0:  # fill interior holes: flood the outside, invert
        ff = sil.copy()
        h, w = sil.shape
        cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
        sil = sil | (ff == 0).astype(np.uint8)
    # smooth the ragged voted outline without shifting the boundary
    sil = (cv2.medianBlur(sil * 255, 5) > 127).astype(np.uint8)
    return sil


# ---------------------------------------------------------------- meshing

def _runs_of_ones(row: np.ndarray):
    idx = np.flatnonzero(row)
    if len(idx) == 0:
        return []
    brk = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[brk + 1]]
    ends = np.r_[idx[brk], idx[-1]]
    return list(zip(starts, ends))


def silhouette_to_volume(sil: np.ndarray) -> np.ndarray | None:
    """Rounded/symmetric depth: every x-run in every silhouette row becomes
    an elliptical cross-section whose depth equals the run's visible width.
    The half-depth map is smoothed across rows so consecutive rows of
    slightly different widths don't leave staircase ridges on the sides.
    2-voxel zero padding keeps the marching-cubes surface closed."""
    ys, xs = np.nonzero(sil)
    if len(ys) == 0:
        return None
    sub = sil[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    Z, W = sub.shape
    half = np.zeros((Z, W), np.float32)
    for z in range(Z):
        for x0, x1 in _runs_of_ones(sub[z]):
            w = x1 - x0 + 1
            a = w / 2.0
            xc = (x0 + x1) / 2.0
            x = np.arange(x0, x1 + 1)
            half[z, x0:x1 + 1] = a * np.sqrt(
                np.clip(1.0 - ((x - xc) / max(a, 1e-6)) ** 2, 0, 1))
    half = gaussian_filter(half, sigma=1.5)
    half[sub == 0] = 0.0

    D = W
    pad = 2
    vol = np.zeros((Z + 2 * pad, D + 2 * pad, W + 2 * pad), np.uint8)
    yc = D // 2 + pad
    for z, xi in zip(*np.nonzero(half > 0.3)):
        h = int(round(half[z, xi]))
        vol[z + pad, yc - h:yc + h + 1, xi + pad] = 1
    return vol


def volume_to_mesh(vol: np.ndarray, step: int = 1,
                   grid_mm: float = GRID_MM) -> trimesh.Trimesh:
    """step > 1 builds a coarser mesh from a downsampled volume (preview)."""
    sub = vol[::step, ::step, ::step]
    f = gaussian_filter(sub.astype(np.float32), sigma=1.0)
    verts, faces, _, _ = marching_cubes(f, level=0.5,
                                        spacing=(grid_mm * step,) * 3)
    # verts axes: (grid row = top-down height, depth, x) -> printer-style
    # X = width, Y = depth (centered), Z = height above base
    x = verts[:, 2] - verts[:, 2].mean()
    y = verts[:, 1] - verts[:, 1].mean()
    z = verts[:, 0].max() - verts[:, 0]
    mesh = trimesh.Trimesh(vertices=np.column_stack([x, y, z]), faces=faces)
    mesh.fix_normals()
    return mesh


def render(mesh: trimesh.Trimesh, out_png: Path, title: str) -> None:
    """3-view preview of the solid: grey shaded, no axes."""
    v, f = mesh.vertices, mesh.faces
    fig = plt.figure(figsize=(13, 4.5))
    for i, (elev, azim) in enumerate([(12, -70), (8, -90), (38, -55)], 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.plot_trisurf(v[:, 0], v[:, 1], f, v[:, 2],
                        color="0.35", edgecolor="none", shade=True)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect(tuple(mesh.extents))
        ax.set_axis_off()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, facecolor="white")
    plt.close(fig)


def height_map_topdown(vol: np.ndarray, grid_mm: float = GRID_MM) -> np.ndarray:
    """Per-(depth, x) column height in mm above the base, from the volume."""
    flipped = vol[::-1]  # index 0 = base
    levels = np.arange(1, flipped.shape[0] + 1, dtype=np.float32)
    return (flipped * levels[:, None, None]).max(axis=0) * grid_mm


# ---------------------------------------------------------------- driver

def solidify_from_silhouette(sil: np.ndarray, grid_mm: float, out_dir: Path,
                             stem: str, provenance: str) -> None:
    """Shared tail: cleaned silhouette -> solid mesh + all output files."""
    sil = clean_silhouette(sil.astype(np.uint8))
    if sil.sum() < 50:
        print(f"  {stem}: empty silhouette after cleaning — skipping")
        return

    sil_img = sil * 255
    cv2.putText(sil_img, f"1 px = {grid_mm} mm", (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, 128, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "solid_silhouette.png"), sil_img)

    vol = silhouette_to_volume(sil)
    if vol is None:
        print(f"  {stem}: empty volume — skipping")
        return
    mesh = volume_to_mesh(vol, grid_mm=grid_mm)
    mesh.export(out_dir / "solid_approx.ply")
    mesh.export(out_dir / "solid_approx.obj")

    hm = height_map_topdown(vol, grid_mm)
    np.save(out_dir / "heightmap.npy", hm)
    hm_png = (255 * hm / hm.max()).astype(np.uint8) if hm.max() > 0 else hm.astype(np.uint8)
    cv2.imwrite(str(out_dir / "heightmap.png"), hm_png)

    ext = mesh.extents
    render(volume_to_mesh(vol, step=2, grid_mm=grid_mm),
           out_dir / "solid_approx.png",
           f"{stem}: approximate solid (frontal silhouette x round depth "
           f"profile) — [{ext[0]:7.1f} {ext[1]:9.1f} {ext[2]:9.1f}] mm")

    print(f"  {provenance} | extents W x D x H = "
          f"{ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm | "
          f"watertight={mesh.is_watertight} | {len(mesh.faces)} faces | "
          f"volume {mesh.volume:.0f} mm^3")
    print(f"  wrote solid_approx.ply/.obj/.png, solid_silhouette.png, "
          f"heightmap.png/.npy in {out_dir}")


def load_legacy_canvases(out_dir: Path) -> np.ndarray | None:
    """Per-frame aligned object canvases cached by the legacy pipeline
    (bit-packed bool arrays on a 900px / 0.15 mm grid)."""
    path = out_dir / "masks_cache.npz"
    if not path.exists():
        return None
    z = np.load(path)
    n, h, w = (int(v) for v in z["cshape"])
    if n < MIN_CACHE_FRAMES or z["canvases"].size != n * h * w // 8:
        return None
    canv = np.unpackbits(z["canvases"].reshape(n, -1), axis=1)
    canv = canv[:, :h * w].reshape(n, h, w).astype(np.uint8)
    # drop frames whose mask area is wildly off the median (bad SAM frames)
    cov = canv.reshape(n, -1).sum(1).astype(np.float64)
    med = np.median(cov)
    keep = (cov > 0.35 * med) & (cov < 2.5 * med)
    return canv[keep] if keep.sum() >= MIN_CACHE_FRAMES else canv


def vote_canvases(canv: np.ndarray) -> np.ndarray:
    """Majority-vote aligned canvases with per-frame x-shift refinement."""
    votes = np.zeros(canv.shape[1:], np.float32)
    for n, sil in enumerate(canv):
        votes += shift_x(sil, refine_shift(sil, votes, n)).astype(np.float32)
    return (votes / len(canv) > VOTE_THR).astype(np.uint8)


def process_video_offline(video_cfg: dict, cfg: dict) -> None:
    """Rebuild the solid without touching segmentation outputs: re-vote the
    legacy per-frame mask cache when a healthy one exists, else reuse the
    stored silhouette PNG."""
    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    stem = video_path.stem
    print(f"[12] solidify (offline): {stem}")

    canv = load_legacy_canvases(out_dir)
    if canv is not None:
        sil = vote_canvases(canv)
        grid_mm = LEGACY_MM_PER_PX
        provenance = f"re-voted {len(canv)} cached frames"
    else:
        img = cv2.imread(str(out_dir / "solid_silhouette.png"), 0)
        if img is None:
            print(f"  {stem}: no masks_cache.npz and no solid_silhouette.png "
                  "— nothing to rebuild from")
            return
        sil = (img > 100).astype(np.uint8)  # legacy openings are gray 128
        grid_mm = GRID_MM if img.shape[0] == GRID_N else LEGACY_MM_PER_PX
        provenance = "rebuilt from stored silhouette PNG"
    solidify_from_silhouette(sil, grid_mm, out_dir, stem, provenance)


def process_video_fresh(video_cfg: dict, cfg: dict) -> None:
    """Sample frames straight from the video and run the trained YOLO on
    them in memory — no pipeline outputs are read for masks or written.
    The fix for videos whose cached masks / silhouettes are corrupt."""
    from fe.calibrate import fit_bed_quad
    from fe.io_video import probe, read_frame
    from fe.segment import PrintSegmenter
    from fe.stabilize import warp_frame

    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    stem = video_path.stem
    print(f"[12] solidify (fresh): {stem}")

    info = probe(video_path)
    stab = None
    stab_path = out_dir / "stabilization.parquet"
    if stab_path.exists():
        stab = pd.read_parquet(stab_path).set_index("frame_idx")

    segmenter = PrintSegmenter(cfg)

    def yolo_frames(idxs):
        recs, quads = [], []
        for fi in idxs:
            frame = read_frame(video_path, int(fi))
            if frame is None:
                continue
            if stab is not None and fi in stab.index and bool(stab.loc[fi, "ok"]):
                s = stab.loc[fi]
                frame = warp_frame(frame, np.array(
                    [[s.m0, s.m1, s.m2], [s.m3, s.m4, s.m5]]))
            segmenter.reset_tracking()  # sampled frames are far apart in time
            dets = segmenter(frame)
            bed = dets.get("bed")
            if bed is not None and bed["mask"] is not None:
                quads.append(fit_bed_quad(bed["mask"]))
            obj = dets.get("printed_object")
            if obj is None or obj["mask"] is None:
                continue
            ys, xs = np.nonzero(obj["mask"])
            if len(ys) < MIN_MASK_PX:
                continue
            recs.append({
                "frame_idx": int(fi), "ys": ys, "xs": xs,
                "box": obj["box_xyxy"], "conf": obj["conf"],
                "toolhead": dets.get("toolhead"),
                "nozzle": dets.get("nozzle_tip"),
            })
        return recs, quads

    pass1 = np.linspace(0, info.n_frames - 1, FRESH_SAMPLES).astype(int)
    recs, quads = yolo_frames(pass1)
    print(f"  sampled {FRESH_SAMPLES} frames -> {len(recs)} with object, "
          f"{len(quads)} bed quads")

    scale_fn = fit_scale_from_quads(quads, cfg["printer"]["bed_size_mm"])
    if scale_fn is None:
        print(f"  {stem}: not enough bed quads for a scale model — skipping")
        return

    def filter_recs(recs):
        cands = []
        for r in recs:
            obj_box = r["box"]
            occluded = False
            for other in ("toolhead", "nozzle"):
                d = r[other]
                if d is not None and box_overlap_frac(
                        obj_box, d["box_xyxy"]) > OCCL_MAX_FRAC:
                    occluded = True
            s = scale_fn(float(obj_box[3]))
            if occluded or s is None or s <= 0:
                continue
            r["s_mm"] = s
            r["h_mm"] = (obj_box[3] - obj_box[1]) * s
            cands.append(r)
        for conf_min in (CONF_MIN, FRESH_CONF_RELAX):
            kept = [r for r in cands if r["conf"] >= conf_min]
            if len(kept) >= MIN_FRAMES:
                break
        if len(kept) >= MIN_FRAMES:
            h95 = np.percentile([r["h_mm"] for r in kept], 95)
            plateau = [r for r in kept if r["h_mm"] >= HEIGHT_PLATEAU * h95]
            if len(plateau) >= MIN_FRAMES:
                kept = plateau
        return kept

    kept = filter_recs(recs)
    print(f"  {len(kept)} frames after occlusion/conf/plateau filters")
    if len(kept) < MIN_FRAMES:
        print(f"  {stem}: fewer than {MIN_FRAMES} usable frames — skipping")
        return

    if len(kept) < 30:  # densify: resample inside the plateau's time window
        f_lo = min(r["frame_idx"] for r in kept)
        f_hi = max(r["frame_idx"] for r in kept)
        span = max(f_hi - f_lo, int(0.05 * info.n_frames))
        dense = np.linspace(max(0, f_lo - span // 4),
                            min(info.n_frames - 1, f_hi + span // 4),
                            FRESH_SAMPLES // 2).astype(int)
        dense = np.setdiff1d(dense, pass1)
        recs2, quads2 = yolo_frames(dense)
        sf2 = fit_scale_from_quads(quads + quads2,
                                   cfg["printer"]["bed_size_mm"])
        if sf2 is not None:
            scale_fn = sf2
        kept = filter_recs(recs + recs2)
        print(f"  densified plateau window [{f_lo}..{f_hi}] "
              f"-> {len(kept)} frames")

    votes = np.zeros((GRID_N, GRID_N), np.float32)
    n = 0
    for r in kept:
        sil = frame_silhouette(r["ys"], r["xs"], r["s_mm"])
        if sil is None:
            continue
        votes += shift_x(sil, refine_shift(sil, votes, n)).astype(np.float32)
        n += 1
    if n < MIN_FRAMES:
        print(f"  {stem}: only {n} silhouettes accumulated — skipping")
        return
    sil = (votes / n > VOTE_THR).astype(np.uint8)
    solidify_from_silhouette(sil, GRID_MM, out_dir, stem,
                             f"fresh YOLO on {n} frames")


def process_video(video_cfg: dict, cfg: dict) -> None:
    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    stem = video_path.stem
    print(f"[12] solidify: {stem}")

    seg, meta = load_stage_outputs(out_dir)
    verify_class_sanity(seg)
    frame_w, frame_h = int(meta.width), int(meta.height)
    bed_size_mm = cfg["printer"]["bed_size_mm"]

    scale_model = fit_scale_model(seg, bed_size_mm)
    if scale_model is None:
        print("  no usable bed quads for a global scale model; "
              "relying on per-frame quads only")

    used = select_frames(seg, bed_size_mm, scale_model)
    n_obj = int(seg["printed_object_conf"].notna().sum())
    print(f"  frames: {n_obj} with object -> {len(used)} selected")
    if len(used) < MIN_FRAMES:
        print(f"  {stem}: fewer than {MIN_FRAMES} usable frames — skipping")
        return

    sil, n_used = accumulate(used, out_dir / "masks", frame_w, frame_h)
    if sil is None:
        print(f"  {stem}: only {n_used} silhouettes accumulated — skipping")
        return
    solidify_from_silhouette(sil, GRID_MM, out_dir, stem,
                             f"used {n_used} frames")


def select_videos(cfg: dict, video_arg: str | None) -> list[dict]:
    """Exact stem match first — plain substring makes "2pm_video" also hit
    "3.42pm_video"."""
    vids = cfg["videos"]
    if not video_arg:
        return vids
    exact = [v for v in vids if Path(v["path"]).stem == video_arg]
    return exact or [v for v in vids if video_arg in v["path"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--offline", action="store_true",
                    help="rebuild from cached canvases / stored silhouette "
                         "PNG instead of segmentation outputs")
    ap.add_argument("--fresh", action="store_true",
                    help="sample frames from the video and run YOLO on them "
                         "in memory (no pipeline outputs read or written)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run = (process_video_fresh if args.fresh
           else process_video_offline if args.offline
           else process_video)
    for video_cfg in select_videos(cfg, args.video):
        try:
            run(video_cfg, cfg)
        except (RuntimeError, FileNotFoundError) as e:
            print(f"  skipped {Path(video_cfg['path']).stem}: {e}")


if __name__ == "__main__":
    main()
