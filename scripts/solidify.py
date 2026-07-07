import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.calibrate import FrameScale, mm_per_px_at
from fe.config import load_config, video_output_dir
from fe.io_video import read_frame
from fe.stabilize import warp_frame

VOXEL_MM = 0.5
SIL_GRID = 900
SIL_MM_PER_PX = 0.15     # metric grid all frame masks are voted on
MAX_FRAMES = 40          # frames given to SAM (the expensive pass)
PASS1_FRAMES = 150       # frames scanned for candidates; mid-print the part
                         # is only briefly unoccluded, so cast a wide net
PROFILE_SMOOTH_MM = 1.5
DARK_STRICT = 55         # black PLA under overcast light
DARK_LOOSE = 100         # spill filter: plate/shadow are lighter than this
MIN_ACCEPTED = 6
CROP_PAD = 120
BRIGHT_TOOLHEAD = 170        # white "Bambu Lab" body above the fan shroud
TOOLHEAD_BAND_MM = (1.5, 6.0)  # band above a blob checked for that body
TOOLHEAD_BRIGHT_FRAC = 0.30
ALIGN_MAX_SHIFT = 20         # px on the metric grid (= 3 mm)
ALIGN_SCALES = (0.97, 0.985, 1.0, 1.015, 1.03)  # per-frame mm/px error ~±2%
VOTE_THR = 0.5
OPEN_VOTE = 0.35             # abstainers vote no, so demand a third of frames
OPEN_MIN_MM2 = 4.0
OPEN_SEED_PCT = 20           # darkest slice of the part that seeds openings
CARVE_FRAC = 0.6             # pocket depth as fraction of local full depth



QCOLS = [f"bed_q{i}{a}" for i in range(4) for a in "xy"]


def fit_scale_model(seg: pd.DataFrame, bed_size_mm: float):
    """Global mm-per-px(row) line + the quads consistent with it.

    The bed slides inside one fixed plane, so the metric scale of a point on
    the plate is a single function of its image row for the whole video.
    Fitting it robustly over every detected quad rejects the bad fits —
    partial quads when the toolhead occludes the plate edge, and
    minAreaRect fallbacks with no perspective."""
    if not set(QCOLS) <= set(seg.columns):
        return None, None
    q = seg[["frame_idx"] + QCOLS].dropna()
    samples, rows = [], []
    for _, r in q.iterrows():
        quad = r[QCOLS].to_numpy().reshape(4, 2).astype(np.float64)
        fl, fr, br, bl = quad
        front, back = np.linalg.norm(fr - fl), np.linalg.norm(br - bl)
        if front < 50 or back < 50:
            continue
        d = mm_per_px_at(quad, bed_size_mm)
        # real perspective always shrinks the back edge noticeably
        if not 1.05 < d["mm_per_px_back"] / d["mm_per_px_front"] < 2.5:
            continue
        samples.append([(d["front_edge_y_px"], d["mm_per_px_front"]),
                        (d["back_edge_y_px"], d["mm_per_px_back"])])
        rows.append(r)
    if len(samples) < 10:
        return None, None
    pts = np.array(samples).reshape(-1, 2)
    # ground-plane perspective: mm/px = 1/(p*y + q) (hyperbolic in the row,
    # linear in its reciprocal), so fit the reciprocal robustly
    inv = 1.0 / pts[:, 1]
    good = np.ones(len(pts), bool)
    for _ in range(4):
        p, q = np.polyfit(pts[good, 0], inv[good], 1)
        res = np.abs(inv - (p * pts[:, 0] + q))
        mad = np.median(res[good]) + 1e-9
        good = res < 4 * mad
    # a quad is trusted only if both its scale samples sit on the line
    ok = good.reshape(-1, 2).all(axis=1)
    good_quads = pd.DataFrame(rows)[ok.tolist()].reset_index(drop=True) \
        if ok.any() else None
    if good_quads is None or len(good_quads) < 5:
        return None, None
    return (lambda y: 1.0 / max(1e-9, p * y + q)), good_quads


def quad_lookup(good_quads: pd.DataFrame):
    """frame_idx -> nearest-in-time trusted bed quad."""
    idx = good_quads.sort_values("frame_idx").set_index("frame_idx")

    def at(fi: int) -> np.ndarray:
        i = idx.index.get_indexer([fi], method="nearest")[0]
        return idx.iloc[i][QCOLS].to_numpy().reshape(4, 2).astype(np.float64)
    return at


def looks_like_toolhead(gray: np.ndarray, comp: np.ndarray, s_mm: float,
                        nozzle_xy: tuple[float, float] | None) -> bool:
    """The fan shroud hangs directly off the white toolhead body, so a
    narrow band just above its top edge is bright. Above the real part
    there is always grey plate/background — even with the head hovering
    there is a visible gap; when the nozzle actually touches the part the
    two blobs merge and that frame has no clean view of the part top
    anyway, so rejecting it too is correct."""
    ys, xs = np.where(comp)
    ytop = ys.min()
    topx = xs[ys < ytop + max(3, int(1.0 / s_mm))]
    # middle of the top edge only — the shroud's sloped corners see past
    # the toolhead into the background
    x0, x1 = topx.min(), topx.max()
    cx0 = int(x0 + 0.2 * (x1 - x0))
    cx1 = max(cx0 + 1, int(x0 + 0.8 * (x1 - x0)) + 1)
    y_a = ytop - int(TOOLHEAD_BAND_MM[1] / s_mm)
    y_b = ytop - int(TOOLHEAD_BAND_MM[0] / s_mm)
    if y_b <= 0:
        return True  # blob runs off the frame top: cannot prove it's the part
    band = gray[max(0, y_a):y_b, cx0:cx1]
    if band.size and (band > BRIGHT_TOOLHEAD).mean() > TOOLHEAD_BRIGHT_FRAC:
        return True
    if nozzle_xy is not None:
        # the part never rises above the nozzle while attached to it;
        # the shroud surrounds the nozzle and extends well above it
        nx, ny = nozzle_xy
        pad = int(2.0 / s_mm)
        if (xs.min() - pad <= nx <= xs.max() + pad
                and ytop - pad <= ny <= ys.max() + pad
                and ytop < ny - pad):
            return True
    return False


def plate_candidates(frame: np.ndarray, gray: np.ndarray, quad: np.ndarray,
                     fs: FrameScale, scale_fn, bed_size_mm: float,
                     nozzle_xy: tuple[float, float] | None = None
                     ) -> tuple[list[dict], int]:
    """Near-black blobs that could be the printed part.

    The toolhead's fan shroud is also black and also hangs inside the plate
    polygon, so no single-frame rule separates them reliably. Every blob
    whose base projects into the bed square is returned with that projected
    base; the caller clusters bases across frames — the part is bolted to
    the plate, so only its base is stationary in bed coordinates."""
    plate = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(plate, [quad.astype(np.int32)], 255)
    # interior only — the plate's edge, handle slots and print bed label are
    # dark and must not become candidates
    plate = cv2.erode(plate, np.ones((41, 41), np.uint8))
    dark = ((gray < DARK_STRICT) & (plate > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, _, _ = cv2.connectedComponentsWithStats(dark)
    h, w = gray.shape
    out = []
    n_head = 0
    for i in range(1, n):
        comp = lab == i
        if comp.sum() < 400:
            continue
        ys, xs = np.where(comp)
        ybot = float(ys.max())
        xbot = float(np.median(xs[ys > ybot - 5]))
        base = fs.px_to_bed_mm(np.array([xbot, ybot]))
        s_mm = float(scale_fn(ybot))
        if base is None or s_mm <= 0:
            continue
        bx, by = base[0]
        if not (-20 <= bx <= bed_size_mm + 20
                and -20 <= by <= bed_size_mm + 20):
            continue
        # plausible part shape: not a purge line, not a speck
        h_mm = (ys.max() - ys.min()) * s_mm
        w_mm = (xs.max() - xs.min()) * s_mm
        if not (5 <= h_mm <= 110 and 5 <= w_mm <= 110 and w_mm / h_mm < 5):
            continue
        if looks_like_toolhead(gray, comp, s_mm, nozzle_xy):
            n_head += 1
            continue
        x1, y1 = max(0, xs.min() - CROP_PAD), max(0, ys.min() - CROP_PAD)
        x2, y2 = min(w, xs.max() + CROP_PAD), min(h, ys.max() + CROP_PAD)
        out.append({"crop": frame[y1:y2, x1:x2].copy(),
                    "gray": gray[y1:y2, x1:x2].copy(),
                    "comp": comp[y1:y2, x1:x2],
                    "base": (float(bx), float(by)), "s_mm": float(s_mm)})
    # a handful of the biggest blobs per frame is plenty
    out.sort(key=lambda d: d["comp"].sum(), reverse=True)
    return out[:4], n_head


def seed_points(comp: np.ndarray, gray: np.ndarray, mm_per_px: float):
    """Positive prompts low on the blob (certainly the part — it rests on
    the plate), negatives above it (never the part; when the blob is taller
    than any plausible print the fan shroud has merged into it, so also
    negate the blob's own top)."""
    ys, xs = np.where(comp)
    ytop, ybot = ys.min(), ys.max()
    pts, labs = [], []
    for q in (0.55, 0.75, 0.9):
        y = int(ytop + q * (ybot - ytop))
        row = xs[ys == y]
        for dy in range(1, 10):
            if len(row):
                break
            row = xs[np.abs(ys - y) <= dy]
        if len(row):
            pts.append([int(np.median(row)), y])
            labs.append(1)
    top_x = int(np.median(xs[ys < ytop + 10]))
    # negative just above the part: climb until clearly off the black part
    # (the blob may be clipped short by the plate polygon, so the pixel
    # right above its top can still be part)
    ny = ytop - 6
    while ny > 5 and gray[ny, top_x] < DARK_LOOSE + 20:
        ny -= 3
    if ny > 5:
        pts.append([top_x, ny])
        labs.append(0)
    if (ybot - ytop) * mm_per_px > 80:  # taller than any plausible print
        pts.append([top_x, ytop + 12])
        labs.append(0)
    return pts, labs


def sam_object_mask(sam, cand: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """SAM2 mask of the printed part on a hi-res crop, validated against the
    dark blob so toolhead/plate grabs are rejected. Returns (mask, vis) in
    crop coordinates."""
    crop, gray, comp = cand["crop"], cand["gray"], cand["comp"]
    ys, xs = np.where(comp)
    pts, labs = seed_points(comp, gray, cand["s_mm"])
    if labs.count(1) < 2:
        return None
    res = sam(crop, points=[pts], labels=[labs], verbose=False)[0]
    if res.masks is None or len(res.masks.data) == 0:
        return None
    m = res.masks.data.cpu().numpy()[0] > 0.5
    if m.shape != gray.shape:
        m = cv2.resize(m.astype(np.uint8), gray.shape[::-1],
                       interpolation=cv2.INTER_NEAREST).astype(bool)
    # the part is black — drop spill onto plate, shadow or grey gantry
    m &= gray < DARK_LOOSE
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                         np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = lab == best

    # sanity vs the seeded blob: similar size, same footprint, still black.
    # The blob only holds the near-black pixels and may be clipped by the
    # plate polygon, so a complete part mask runs ~1-3x its area.
    area, carea = float(m.sum()), float(comp.sum())
    mys, mxs = np.where(m)
    if not (0.6 * carea <= area <= 4.0 * carea):
        return None
    if abs(int(mys.max()) - int(ys.max())) > 20:
        return None
    if float(gray[m].mean()) > 75:
        return None
    if (mxs.max() - mxs.min()) > 1.6 * (xs.max() - xs.min()):
        return None

    vis = crop.copy()
    vis[m] = (0.55 * vis[m] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
    for (px, py), l in zip(pts, labs):
        cv2.circle(vis, (int(px), int(py)), 5,
                   (0, 0, 255) if l else (255, 0, 0), -1)
    return m, vis


def opening_evidence(sam, crop: np.ndarray, gray: np.ndarray,
                     mask: np.ndarray, s_mm: float) -> np.ndarray:
    """Float {0,1} map of openings (the bore) inside the part mask.

    Shading on black PLA is nearly as dark as a cavity, so darkness alone
    cannot trace an opening — the darkest slice of the part only *seeds*
    candidates. SAM prompted at a seed with far-away negatives traces the
    actual rim; containment, size and solidity then reject grabs of the
    whole part or of diffuse shade, so a frame with no real opening
    abstains (all-zero) and votes no."""
    zeros = np.zeros(gray.shape, np.float32)
    core = cv2.erode(mask.astype(np.uint8),
                     np.ones((max(3, int(1.0 / s_mm)),) * 2, np.uint8)) > 0
    vals = gray[core]
    if len(vals) < 500:
        return zeros
    t = np.percentile(vals, OPEN_SEED_PCT)
    dark = (core & (gray < t)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    nd, dl, ds, _ = cv2.connectedComponentsWithStats(dark)
    if nd < 2:
        return zeros
    out = zeros.copy()
    cys, cxs = np.where(core)
    msum = float(core.sum())
    order = np.argsort(-ds[1:, cv2.CC_STAT_AREA]) + 1
    for c in order[:2]:
        if ds[c, cv2.CC_STAT_AREA] < (2.0 / s_mm) ** 2:
            break
        # seed at the component's deepest interior point
        dt = cv2.distanceTransform((dl == c).astype(np.uint8),
                                   cv2.DIST_L2, 3)
        py, px = np.unravel_index(int(np.argmax(dt)), dt.shape)
        # negatives on the part far from the seed, spread by quadrant
        d2 = np.hypot(cxs - px, cys - py)
        far = d2 > 0.6 * d2.max()
        ang = np.arctan2(cys[far] - py, cxs[far] - px)
        pts, labs = [[int(px), int(py)]], [1]
        for a0 in (-np.pi, -np.pi / 2, 0, np.pi / 2):
            sel = (ang >= a0) & (ang < a0 + np.pi / 2)
            if sel.any():
                i = np.argmax(d2[far][sel])
                pts.append([int(cxs[far][sel][i]), int(cys[far][sel][i])])
                labs.append(0)
        if labs.count(0) < 2:
            continue
        res = sam(crop, points=[pts], labels=[labs], verbose=False)[0]
        if res.masks is None or len(res.masks.data) == 0:
            continue
        om = res.masks.data.cpu().numpy()[0] > 0.5
        if om.shape != gray.shape:
            om = cv2.resize(om.astype(np.uint8), gray.shape[::-1],
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        area = float(om.sum())
        if not (0.02 * msum <= area <= 0.5 * msum):
            continue
        if (om & core).sum() / max(1.0, area) < 0.9:
            continue
        cnts, _ = cv2.findContours(om.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        if area / max(1.0, cv2.contourArea(hull)) < 0.85:
            continue
        out[om] = 1.0
    return out


def align_canvases(stack: np.ndarray, aux: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Footprint anchoring is only good to a few px and per-frame mm/px
    carries ~2% error; the resulting smear at the vote melts small
    features (flange tabs). Refine each canvas against the median shape
    by a small isotropic scale + translation, applying the same transform
    to the opening-evidence canvas."""
    g = stack.shape[1]
    ax, ay = g // 2, g - 60  # the footprint anchor stays pinned
    hann = cv2.createHanningWindow((g, g), cv2.CV_32F)
    out, aux0, aux = stack.copy(), aux, aux.copy()
    for _ in range(2):  # build median -> realign -> rebuild
        refm = out.mean(axis=0) > 0.5
        refb = cv2.GaussianBlur(refm.astype(np.float32), (0, 0), 3)
        for i in range(len(stack)):
            src = stack[i].astype(np.float32)  # always warp the original
            best_iou, best_M = 0.0, None
            for s in ALIGN_SCALES:
                M = np.array([[s, 0, (1 - s) * ax], [0, s, (1 - s) * ay]],
                             np.float64)
                scaled = cv2.warpAffine(src, M, (g, g))
                (dx, dy), _ = cv2.phaseCorrelate(
                    refb, cv2.GaussianBlur(scaled, (0, 0), 3), hann)
                # IoU arbitrates the phase-correlation sign convention
                for sgn in ((0, 0), (dx, dy), (-dx, -dy)):
                    if np.hypot(*sgn) > ALIGN_MAX_SHIFT:
                        continue
                    M2 = M.copy()
                    M2[:, 2] += sgn
                    cand = cv2.warpAffine(src, M2, (g, g)) > 0.5
                    iou = (cand & refm).sum() / max(1, (cand | refm).sum())
                    if iou > best_iou:
                        best_iou, best_M = iou, M2
            if best_M is not None:
                out[i] = cv2.warpAffine(src, best_M, (g, g)) > 0.5
                aux[i] = cv2.warpAffine(aux0[i], best_M, (g, g))
    return out, aux


def final_silhouette(seg: pd.DataFrame, frames: pd.DataFrame,
                     video_path: Path, stab: pd.DataFrame,
                     last_seconds: float, fps: float, bed_size_mm: float,
                     debug_out: Path | None = None
                     ) -> tuple[np.ndarray, np.ndarray] | None:
    """Median-vote silhouette over sharp frames near the end of the video,
    with per-frame SAM2 masks normalized to a common metric scale. Returns
    (silhouette, voted dark openings) or None."""
    from ultralytics import SAM
    df = seg.merge(frames[["frame_idx", "blur_score", "is_blurry"]],
                   on="frame_idx")
    df = df[~df.is_blurry]
    cutoff = df.frame_idx.max() - last_seconds * fps
    df = df[df.frame_idx >= cutoff]
    scale_fn, good_quads = fit_scale_model(seg, bed_size_mm)
    if scale_fn is None:
        print(f"[12] {video_path.stem}: no consistent bed quads for scale")
        return None
    quad_at = quad_lookup(good_quads)
    # the bed slings while printing, so a quad more than ~1 s away no longer
    # says where the plate is — keep only frames with a fresh trusted quad
    quad_fis = good_quads.frame_idx.to_numpy()
    gap = np.abs(df.frame_idx.to_numpy()[:, None]
                 - quad_fis[None, :]).min(axis=1)
    df = df[gap <= fps].nlargest(PASS1_FRAMES, "blur_score")
    if len(df) < MIN_ACCEPTED:
        return None

    # pass 1: dark-blob candidates per frame with bed-plane base locations
    fs = FrameScale(bed_size_mm)
    per_frame: list[tuple[float, list[dict]]] = []
    n_head_total = 0
    has_nozzle = "nozzle_tip_x1" in df.columns
    for r in df.itertuples():
        fi = int(r.frame_idx)
        frame = read_frame(video_path, fi)
        if fi in stab.index and stab.loc[fi]["ok"]:
            s = stab.loc[fi]
            M = np.array([[s.m0, s.m1, s.m2], [s.m3, s.m4, s.m5]])
            frame = warp_frame(frame, M)
        quad = quad_at(fi)
        if not fs.update(quad):
            continue
        nozzle_xy = None
        if has_nozzle and pd.notna(r.nozzle_tip_x1):
            nozzle_xy = ((r.nozzle_tip_x1 + r.nozzle_tip_x2) / 2,
                         (r.nozzle_tip_y1 + r.nozzle_tip_y2) / 2)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cands, n_head = plate_candidates(frame, gray, quad, fs, scale_fn,
                                         bed_size_mm, nozzle_xy)
        n_head_total += n_head
        if cands:
            per_frame.append((float(r.blur_score), cands))

    # The part is bolted to the plate: across frames its projected base
    # stays put in a tight cluster. The fan shroud also recurs, but it is
    # elevated, and an elevated point always projects BEHIND its true spot
    # on the bed plane — so among well-supported clusters the most forward
    # one (smallest bed y) is the part.
    bases = np.array([c["base"] for _, cands in per_frame for c in cands])
    if len(bases) < MIN_ACCEPTED:
        why = (f" ({n_head_total} blobs rejected as toolhead shroud — part "
               "occluded, likely a mid-print video)"
               if n_head_total > len(bases) else "")
        print(f"[12] {video_path.stem}: only {len(bases)} clean part "
              f"candidates in the last {last_seconds:.0f}s{why}")
        return None
    support = np.array([
        sum(1 for _, cands in per_frame
            if min(np.hypot(c["base"][0] - b[0], c["base"][1] - b[1])
                   for c in cands) <= 15.0)
        for b in bases])
    strong = support >= max(MIN_ACCEPTED, int(0.5 * support.max()))
    if not strong.any():
        print(f"[12] {video_path.stem}: no stable base cluster "
              f"(best support {int(support.max())} frames)")
        return None
    # purge waste and plate-edge artifacts cluster at the rim; prints land
    # in the plate interior, so an interior cluster wins even with weaker
    # support (mid-print the part is often the rarer clean detection)
    interior = ((bases[:, 0] > 25) & (bases[:, 0] < bed_size_mm - 25)
                & (bases[:, 1] > 25) & (bases[:, 1] < bed_size_mm - 25))
    for pick in (strong & interior, (support >= MIN_ACCEPTED) & interior,
                 strong):
        if pick.any():
            break
    b0 = bases[pick][np.argmin(bases[pick, 1])]
    inl = bases[np.hypot(bases[:, 0] - b0[0], bases[:, 1] - b0[1]) <= 15.0]
    part_xy = np.median(inl, axis=0)
    print(f"[12] {video_path.stem}: {len(per_frame)} frames with candidates, "
          f"part base at bed ({part_xy[0]:.0f}, {part_xy[1]:.0f}) mm, "
          f"support {int(support.max())}")

    # pass 2: SAM on the cluster-consistent blob of each frame — capped at
    # the MAX_FRAMES sharpest, since pass 1 casts a much wider net
    sam = SAM(str(Path(__file__).resolve().parent.parent / "sam2.1_s.pt"))
    canvases, aux_canvases, vis_tiles = [], [], []
    n_off, n_sam, n_size = 0, 0, 0
    matched = []
    for blur, cands in per_frame:
        cand = min(cands, key=lambda c: np.hypot(c["base"][0] - part_xy[0],
                                                 c["base"][1] - part_xy[1]))
        if np.hypot(cand["base"][0] - part_xy[0],
                    cand["base"][1] - part_xy[1]) > 15.0:
            n_off += 1
            continue
        matched.append((blur, cand))
    matched.sort(key=lambda t: -t[0])
    for blur, cand in matched[:MAX_FRAMES]:
        got = sam_object_mask(sam, cand)
        if got is None:
            n_sam += 1
            continue
        mask, vis = got

        # normalize to the common metric grid: the bed slings along Y, so
        # mm/px varies frame to frame
        f = cand["s_mm"] / SIL_MM_PER_PX
        mm_mask = cv2.resize(mask.astype(np.uint8), None, fx=f, fy=f,
                             interpolation=cv2.INTER_NEAREST)
        ys, xs = np.where(mm_mask > 0)
        if len(ys) < 50:
            n_size += 1
            continue
        h_mm = (ys.max() - ys.min()) * SIL_MM_PER_PX
        w_mm = (xs.max() - xs.min()) * SIL_MM_PER_PX
        if not (8 <= h_mm <= 90 and 8 <= w_mm <= 90):
            n_size += 1
            continue
        # anchor by the footprint (bottom rows): it is on the plate and never
        # occluded, unlike the centroid which shifts with shroud remnants
        foot = xs[ys > ys.max() - int(3.0 / SIL_MM_PER_PX)]
        dy = (SIL_GRID - 60) - ys.max()
        dx = SIL_GRID // 2 - int(np.median(foot))
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < SIL_GRID) & (x2 >= 0) & (x2 < SIL_GRID)
        canvas = np.zeros((SIL_GRID, SIL_GRID), bool)
        canvas[y2[ok], x2[ok]] = True
        canvases.append(canvas)
        # opening evidence rides the exact same resize + anchor transform
        ev = opening_evidence(sam, cand["crop"], cand["gray"], mask,
                              cand["s_mm"])
        ev = cv2.resize(ev, mm_mask.shape[::-1],
                        interpolation=cv2.INTER_LINEAR)
        eys, exs = np.where(ev > 0.5)
        ey2, ex2 = eys + dy, exs + dx
        eok = (ey2 >= 0) & (ey2 < SIL_GRID) & (ex2 >= 0) & (ex2 < SIL_GRID)
        aux = np.zeros((SIL_GRID, SIL_GRID), np.float32)
        aux[ey2[eok], ex2[eok]] = 1.0
        aux_canvases.append(aux)
        vis_tiles.append(cv2.resize(vis, (300, 300)))

    print(f"[12] {video_path.stem}: {len(canvases)} accepted "
          f"({n_off} off-cluster, {n_sam} sam-rejected, {n_size} size)")
    if len(canvases) < MIN_ACCEPTED:
        if n_head_total >= MIN_ACCEPTED:
            print(f"[12] {video_path.stem}: {n_head_total} toolhead-shroud "
                  "grabs rejected — the part is occluded by the toolhead in "
                  "nearly every late frame; likely a mid-print video (a "
                  "larger --last-seconds may help)")
        return None
    # consensus filter: drop frames that disagree with the median shape
    # (occasional toolhead-shroud or mis-fit quad grabs survive per-frame
    # checks but are a minority)
    stack = np.stack(canvases)
    ref = stack.mean(axis=0) > 0.5
    iou = np.array([(c & ref).sum() / max(1, (c | ref).sum()) for c in stack])
    keep = iou >= 0.45
    print(f"[12] {video_path.stem}: {len(canvases)} frames accepted, "
          f"{int(keep.sum())} in consensus")
    if keep.sum() < MIN_ACCEPTED:
        return None
    # the loose consensus filter runs first so a surviving bad mask can't
    # seed the alignment reference
    stack, auxs = align_canvases(stack[keep], np.stack(aux_canvases)[keep])
    votes = stack.mean(axis=0)
    vis_tiles = [t for t, k in zip(vis_tiles, keep) if k][:8]
    if debug_out is not None and vis_tiles:
        rows = [np.hstack(vis_tiles[i:i + 4])
                for i in range(0, len(vis_tiles), 4)]
        rows = [r if r.shape[1] == rows[0].shape[1] else
                cv2.copyMakeBorder(r, 0, 0, 0, rows[0].shape[1] - r.shape[1],
                                   cv2.BORDER_CONSTANT) for r in rows]
        cv2.imwrite(str(debug_out), np.vstack(rows))

    sil = (votes > VOTE_THR).astype(np.uint8) * 255
    # close pinholes left by the vote, but keep real openings
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, hier = cv2.findContours(sil, cv2.RETR_CCOMP,
                                      cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    outer = max(range(len(contours)),
                key=lambda i: cv2.contourArea(contours[i]))
    filled = np.zeros_like(sil)
    cv2.drawContours(filled, contours, outer, 255, cv2.FILLED)
    # re-carve interior holes big enough to be part geometry (a camera-facing
    # through-hole or the ~2mm light-through screw holes), not noise
    min_hole = max(30.0, 0.0015 * cv2.contourArea(contours[outer]))
    for i, h in enumerate(hier[0]):
        if h[3] == outer and cv2.contourArea(contours[i]) >= min_hole:
            cv2.drawContours(filled, contours, i, 0, cv2.FILLED)
    # the vote boundary is lumpy from per-frame mask jitter — smooth it
    filled = cv2.GaussianBlur(filled, (0, 0), 1.2)
    sil = ((filled > 127).astype(np.uint8)) * 255

    # openings: SAM-traced dark cavities recurring across frames — the bore
    # and outlet interiors. A pixel vote blurs the rim with per-frame
    # shift/scale residue and thresholding then shrinks it, so instead fit
    # an ellipse per frame and take the parameter median per cluster.
    min_px = OPEN_MIN_MM2 / SIL_MM_PER_PX ** 2
    ells = []
    for a in auxs:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(
            (a > 0.5).astype(np.uint8))
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_px:
                continue
            cnts, _ = cv2.findContours((lab == i).astype(np.uint8),
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
            c = max(cnts, key=cv2.contourArea)
            if len(c) >= 5:
                ells.append(cv2.fitEllipse(c))
    n_ev = int(sum(a.max() > 0 for a in auxs))
    print(f"[12] {video_path.stem}: opening evidence in {n_ev}/{len(auxs)} "
          f"frames ({len(ells)} ellipse fits)")
    openings = np.zeros_like(sil)
    if ells:
        centers = np.array([e[0] for e in ells])
        used = np.zeros(len(ells), bool)
        need = max(4, int(0.25 * len(auxs)))  # recurring, not a stray shadow
        for i in range(len(ells)):
            if used[i]:
                continue
            near = np.hypot(centers[:, 0] - centers[i][0],
                            centers[:, 1] - centers[i][1]) < 40
            group = [e for e, nr, u in zip(ells, near, used) if nr and not u]
            used |= near
            if len(group) < need:
                continue
            # frames where SAM traced only the cavity's shadow crescent fit
            # a much smaller ellipse — they must not drag the median down
            areas = np.array([e[1][0] * e[1][1] for e in group])
            group = [e for e, a in zip(group, areas) if a >= 0.5 * areas.max()]
            cx = float(np.median([e[0][0] for e in group]))
            cy = float(np.median([e[0][1] for e in group]))
            a1 = float(np.median([min(e[1]) for e in group]))
            a2 = float(np.median([max(e[1]) for e in group]))
            # angles are axial (period 180°): median on the doubled angle
            th = np.deg2rad([e[2] for e in group]) * 2
            ang = float(np.rad2deg(np.arctan2(np.median(np.sin(th)),
                                              np.median(np.cos(th)))) / 2)
            cv2.ellipse(openings, ((cx, cy), (a1, a2), ang), 255, cv2.FILLED)
    openings &= sil
    return sil, openings


def solidify(sil: np.ndarray, openings: np.ndarray, mm_per_px: float):
    """Filled frontal silhouette -> voxel volume with a rounded depth profile.

    Each height-row gets a circular cross-section: depth extent is largest at
    the row's horizontal center and tapers to zero at its sides (depth = row
    width at the midline). Columns the silhouette excludes — including real
    through-holes — stay empty through the full depth. Voted dark openings
    are then carved out: a component that reaches the silhouette's top edge
    is an upward-facing outlet (vertical bore), an interior one becomes a
    pocket into the camera-facing surface. The real bore may sit well off the
    view axis; an axis-aligned pocket is the honest 2.5D approximation.
    """
    ys, xs = np.where(sil > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    crop = sil[y0:y1 + 1, x0:x1 + 1] > 0
    step = max(1, int(round(VOXEL_MM / mm_per_px)))
    crop = crop[::step, ::step]
    ocrop = openings[y0:y1 + 1, x0:x1 + 1][::step, ::step] > 0
    H, W = crop.shape
    half_w = np.zeros(H)
    center = np.zeros(H)
    for i in range(H):
        cols = np.where(crop[i])[0]
        if len(cols):
            half_w[i] = (cols.max() - cols.min()) / 2
            center[i] = (cols.max() + cols.min()) / 2
    # median over the occupied span: kills single-row mask jitter but keeps
    # real steps (a boxcar mean melts the flange into the tube above it)
    from scipy.ndimage import gaussian_filter, median_filter
    k = max(1, int(round(PROFILE_SMOOTH_MM / VOXEL_MM)))
    occ = np.where(half_w > 0)[0]
    if k > 1 and len(occ):
        r0, r1 = occ.min(), occ.max()
        half_w[r0:r1 + 1] = median_filter(half_w[r0:r1 + 1], size=k,
                                          mode="nearest")
        center[r0:r1 + 1] = median_filter(center[r0:r1 + 1], size=k,
                                          mode="nearest")
    D = int(np.ceil(half_w.max())) * 2 + 5
    vol = np.zeros((H, W, D), bool)
    yy = np.abs(np.arange(D) - D // 2)
    jj = np.arange(W)
    for i in range(H):
        if half_w[i] < 1:
            continue
        t = np.clip(1.0 - ((jj - center[i]) / half_w[i]) ** 2, 0.0, None)
        depth = half_w[i] * np.sqrt(t)
        vol[i] = crop[i][:, None] & (yy[None, :] <= depth[:, None])
    if ocrop.any():
        kk = np.arange(D)
        top_row = np.where(crop.any(axis=0), crop.argmax(axis=0), H)
        nlab, olab = cv2.connectedComponents(ocrop.astype(np.uint8))
        for c in range(1, nlab):
            cys, cxs = np.where(olab == c)
            cols = np.unique(cxs)
            near_top = np.mean([cys[cxs == j].min() <= top_row[j] + 3
                                for j in cols])
            if near_top >= 0.3:
                # outlet breaking the top edge: vertical circular bore down
                # to the component's lowest row
                cx = float(cxs.mean())
                r = max(1.0, (cols.max() - cols.min()) / 2)
                dj = np.abs(jj - cx)
                span = np.sqrt(np.clip(r ** 2 - dj ** 2, 0.0, None))
                cyl = ((dj <= r)[:, None]
                       & (np.abs(kk[None, :] - D // 2) <= span[:, None]))
                vol[:cys.max() + 1] &= ~cyl[None, :, :]
            else:
                # interior opening (the bore): pocket carved from the
                # camera-facing surface to CARVE_FRAC of the local depth
                for i in np.unique(cys):
                    if half_w[i] < 1:
                        continue
                    js = cxs[cys == i]
                    t = np.clip(1.0 - ((js - center[i]) / half_w[i]) ** 2,
                                0.0, None)
                    d = half_w[i] * np.sqrt(t)
                    a = np.floor(D // 2 - d).astype(int)
                    b = np.ceil(D // 2 - d + CARVE_FRAC * 2 * d).astype(int)
                    for j, ja, jb in zip(js, a, b):
                        vol[i, j, max(0, ja):min(D, jb + 1)] = False
    import trimesh
    from skimage import measure
    # pad so the base (which fills the last row) still closes into a surface
    volf = gaussian_filter(np.pad(vol, 1).astype(np.float32), sigma=0.7)
    verts, faces, _, _ = measure.marching_cubes(
        volf, level=0.5, spacing=(VOXEL_MM,) * 3)
    # axes: 0 = down the image (flip to +Z up), 1 = X, 2 = depth Y
    v = np.column_stack([verts[:, 1], verts[:, 2],
                         (H * VOXEL_MM) - verts[:, 0]])
    mesh = trimesh.Trimesh(vertices=v, faces=faces[:, ::-1], process=True)
    mesh.fix_normals()  # the axis remap flips handedness
    # Taubin does not shrink, so the flange tabs and carved rims keep size
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=10)
    return mesh


def render(mesh, out_png: Path, title: str):
    fig = plt.figure(figsize=(13, 4.5))
    ext = np.ptp(mesh.vertices, axis=0)
    for i, (el, az) in enumerate([(15, -55), (10, 20), (35, -120)]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1],
                        mesh.faces, mesh.vertices[:, 2],
                        color="dimgray", edgecolor="none", shade=True)
        ax.view_init(el, az)
        ax.set_box_aspect(ext)
        ax.set_axis_off()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)


def process_video(video_cfg: dict, cfg: dict, last_seconds: float) -> None:
    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    seg = pd.read_parquet(out_dir / "segmentation.parquet")
    frames = pd.read_parquet(out_dir / "frames.parquet")
    meta = pd.read_parquet(out_dir / "video_meta.parquet").iloc[0]
    stab = pd.read_parquet(out_dir / "stabilization.parquet"
                           ).set_index("frame_idx")

    got = final_silhouette(seg, frames, video_path, stab, last_seconds,
                           float(meta.fps), cfg["printer"]["bed_size_mm"],
                           debug_out=out_dir / "solid_debug.jpg")
    if got is None:
        print(f"[12] {video_path.stem}: not enough clean object views "
              "(sharp late frames with the part visible on the plate)")
        return
    sil, openings = got
    out = sil.copy()
    out[openings > 0] = 128  # openings burned in as gray for inspection
    cv2.imwrite(str(out_dir / "solid_silhouette.png"), out)
    mesh = solidify(sil, openings, SIL_MM_PER_PX)
    mesh.export(str(out_dir / "solid_approx.ply"))
    mesh.export(str(out_dir / "solid_approx.obj"))
    render(mesh, out_dir / "solid_approx.png",
           f"{video_path.stem}: approximate solid "
           f"(frontal silhouette x round depth profile) — "
           f"{np.ptp(mesh.vertices, axis=0).round(1)} mm")
    print(f"[12] {video_path.stem}: {len(mesh.faces)} faces, extents "
          f"{np.ptp(mesh.vertices, axis=0).round(1)} mm -> "
          f"{out_dir/'solid_approx.ply'} (+ .obj, preview .png, "
          "silhouette .png, debug .jpg)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--last-seconds", type=float, default=45)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for video_cfg in cfg["videos"]:
        if args.video and args.video not in video_cfg["path"]:
            continue
        process_video(video_cfg, cfg, args.last_seconds)


if __name__ == "__main__":
    main()
