"""[09] Reconstruct the printed part, layer by layer, from every frame.

Measures the object's width at every height by pooling thousands of frames,
turns that profile into a solid, and reports dimensions, per-layer geometry and
volume — together with an honest estimate of how repeatable the measurement is.

    python scripts/reconstruct.py --video 3.54pm
    python scripts/reconstruct.py --video 3.54pm --depth axisymmetric
    python scripts/reconstruct.py --video 3.54pm --depth 16.0
    python scripts/reconstruct.py --video 3.54pm --no-check   # skip split-half

What is measured and what is assumed
------------------------------------
Measured: the height of the part, its width at every layer, the outline, and
how much those vary between frames.

Assumed: the depth (front-to-back extent). One fixed camera 11.5 degrees above
the bed never sees the part from the side, so depth cannot be recovered — see
fe/profile.py. The default ``planar`` model gives every layer the same depth,
measured from the tube diameter at the top of the part, which is right for a
part that bends in the image plane such as a pipe elbow. ``axisymmetric``
instead sets depth = width at each height, which is right for a body of
revolution. The report prints the volume under both so the assumption is
visible rather than buried.

Outputs in output/<video>/:
    reconstruction.png        profile, cross-sections, agreement check
    reconstruction_3d.png     three views of the reconstructed solid
    reconstruction.ply/.obj   the solid, in millimetres
    reconstruction.xlsx       per-layer width, depth, area, running volume
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import trimesh
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.config import load_config, video_output_dir
from fe.defect_events import derive_signals
from fe.plotstyle import (AXIS, GRID, INK, INK_2, MUTED, SERIES, SURFACE,
                          footer, new_figure, style_ax, title)
from fe.profile import (agreement_scores, build_profile, build_volume, compare,
                        cross_sections, depth_for, frame_agreement,
                        hull_volume_mm3, split_half, tube_diameter)


def usable_frames(out_dir: Path, cfg: dict) -> pd.DataFrame:
    """Frames where the object was genuinely tracked.

    Reuses the same quality gate the defect detector uses, so a frame the rest
    of the program refuses to measure does not quietly shape the geometry here.
    """
    seg = pd.read_parquet(out_dir / "segmentation.parquet")
    heights = pd.read_parquet(out_dir / "heights.parquet")
    frames = pd.read_parquet(out_dir / "frames.parquet")

    df = frames[["frame_idx", "t_video_s", "is_blurry"]].merge(
        seg[["frame_idx", "object_mask_file", "printed_object_conf"]],
        on="frame_idx", how="left").rename(
        columns={"printed_object_conf": "object_conf"})
    keep = [c for c in ("height_mm", "width_mm", "centroid_x_px", "mm_per_px")
            if c in heights.columns]
    df = df.merge(heights[["frame_idx"] + keep], on="frame_idx", how="left")

    gated = derive_signals(df, cfg["printer"]["layer_height_mm"])
    return gated[gated["valid"] & gated["object_mask_file"].notna()].copy()


def mesh_from_volume(vol: np.ndarray, grid_mm: float) -> trimesh.Trimesh:
    f = gaussian_filter(vol.astype(np.float32), sigma=1.0)
    verts, faces, _, _ = marching_cubes(f, level=0.5, spacing=(grid_mm,) * 3)
    # marching-cubes axes are (layer, depth, width); printers think in
    # X = width, Y = depth, Z = height above the base
    x = verts[:, 2] - verts[:, 2].mean()
    y = verts[:, 1] - verts[:, 1].mean()
    z = verts[:, 0] - verts[:, 0].min()
    mesh = trimesh.Trimesh(vertices=np.column_stack([x, y, z]), faces=faces)
    mesh.fix_normals()
    return mesh


# ------------------------------------------------------------------ figures

def fig_profile(prof, sections, check, stem, depth_model, out_png):
    fig = new_figure((13, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.52, wspace=0.24,
                          left=0.07, right=0.98, top=0.88, bottom=0.08)

    # --- width against height, with the spread across frames
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid_axis="both")
    ax.fill_between(prof.z_mm, prof.width_lo, prof.width_hi, color=SERIES[0],
                    alpha=0.22, lw=0, label="middle 50% of frames")
    ax.plot(prof.z_mm, prof.width_mm, "-", lw=2, color=SERIES[0],
            label="median width")
    d = tube_diameter(prof)
    ax.axhline(d, color=AXIS, lw=1)
    ax.annotate(f"tube diameter at the top: {d:.1f} mm", xy=(0, d),
                xycoords=("axes fraction", "data"), xytext=(4, 4),
                textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlabel("height above the base (mm)", fontsize=9, color=INK_2)
    ax.set_ylabel("width (mm)", fontsize=9, color=INK_2)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK_2, loc="lower left")
    title(ax, "Width at every layer",
          "measured — pooled over every frame that had printed that height")

    # --- how many frames back each height
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid_axis="both")
    ax.fill_between(prof.z_mm, 0, prof.n_frames, color=SERIES[2], alpha=0.55, lw=0)
    ax.set_xlabel("height above the base (mm)", fontsize=9, color=INK_2)
    ax.set_ylabel("frames measuring this height", fontsize=9, color=INK_2)
    title(ax, "Evidence behind each layer",
          "the top of the part is seen by the fewest frames, so trust it least")

    # --- the measured outline
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, grid_axis="both")
    g = prof.grid_mm
    z0 = int(round(prof.z_mm[0] / g))
    sub = prof.silhouette[z0:z0 + len(prof.z_mm)]
    xs = np.flatnonzero(sub.any(axis=0))
    if len(xs):
        sub = sub[:, xs.min():xs.max() + 1]
        extent = [-sub.shape[1] * g / 2, sub.shape[1] * g / 2,
                  prof.z_mm.min(), prof.z_mm.max()]
        ax.imshow(sub, origin="lower", extent=extent, cmap="Blues",
                  interpolation="nearest", aspect="equal", vmin=0, vmax=1.4)
    ax.set_xlabel("width (mm)", fontsize=9, color=INK_2)
    ax.set_ylabel("height (mm)", fontsize=9, color=INK_2)
    title(ax, "Measured outline (front view)",
          "the consensus silhouette every dimension is derived from")

    # --- repeatability
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, grid_axis="both")
    if check:
        ax.plot(check["z"], check["a"], "-", lw=1.6, color=SERIES[0],
                label="odd-numbered frames")
        ax.plot(check["z"], check["b"], "-", lw=1.6, color=SERIES[1],
                label="even-numbered frames")
        ax.legend(fontsize=8, frameon=False, labelcolor=INK_2, loc="lower left")
        sub = (f"two independent halves disagree by "
               f"{check['stats']['width_mean_abs_diff_mm']:.2f} mm on average")
    else:
        ax.text(0.5, 0.5, "split-half check skipped (--no-check)",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=9.5, color=MUTED, style="italic")
        sub = "run without --no-check to measure repeatability"
    ax.set_xlabel("height above the base (mm)", fontsize=9, color=INK_2)
    ax.set_ylabel("width (mm)", fontsize=9, color=INK_2)
    title(ax, "Repeatability check", sub)

    vol = hull_volume_mm3(sections, prof.grid_mm)
    fig.suptitle(f"{stem} — reconstructed part: {prof.height_mm:.1f} mm tall, "
                 f"{prof.max_width_mm:.1f} mm at its widest, "
                 f"solid hull {vol / 1000:.1f} cm³",
                 fontsize=14, color=INK, x=0.008, ha="left", y=0.975)
    fig.text(0.008, 0.935, f"depth model: {depth_model} — width is measured, "
             f"depth is assumed (one fixed camera cannot see it)",
             fontsize=8.5, color=MUTED, ha="left")
    footer(fig, "Figure — layer-by-layer reconstruction. Volume is the solid "
                "hull; a silhouette cannot see internal voids such as a bore.")
    fig.savefig(out_png, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_check(out_dir: Path, video_path: Path, prof, frames, scores, stem,
              out_png) -> None:
    """The reconstruction drawn back onto the frames it came from.

    Numbers are easy to trust wrongly. This puts the reconstructed outline on
    top of the real part so the fit can be judged by eye, at four moments
    spread through the print.
    """
    try:
        import cv2
        from fe.io_video import read_frame
        from fe.stabilize import warp_frame
    except Exception:
        return
    seg = pd.read_parquet(out_dir / "segmentation.parquet").set_index("frame_idx")
    stab_p = out_dir / "stabilization.parquet"
    stab = pd.read_parquet(stab_p).set_index("frame_idx") if stab_p.exists() else None
    masks_dir = out_dir / "masks"

    picks = frames.iloc[np.linspace(0.35 * len(frames), len(frames) - 1,
                                    4).astype(int)]
    iou_by_frame = scores.set_index("frame_idx")["iou"] if not scores.empty else None

    tiles = []
    for _, r in picks.iterrows():
        fi = int(r["frame_idx"])
        crop = cv2.imread(str(masks_dir / r["object_mask_file"]),
                          cv2.IMREAD_GRAYSCALE)
        if crop is None or fi not in seg.index:
            continue
        got = frame_agreement(prof, crop, float(r["mm_per_px"]))
        if got is None:
            continue
        iou, poly = got

        sr = seg.loc[fi]
        if isinstance(sr, pd.DataFrame):
            sr = sr.iloc[0]
        try:
            frame = read_frame(video_path, fi)
        except Exception:
            continue
        if stab is not None and fi in stab.index and bool(stab.loc[fi, "ok"]):
            s = stab.loc[fi]
            frame = warp_frame(frame, np.array([[s.m0, s.m1, s.m2],
                                                [s.m3, s.m4, s.m5]]))
        x1, y1 = int(sr.printed_object_x1), int(sr.printed_object_y1)
        x2, y2 = int(sr.printed_object_x2), int(sr.printed_object_y2)
        ox, oy = max(0, x1 - 10), max(0, y1 - 10)

        pts = (poly + np.array([ox, oy])).astype(np.int32)
        cv2.polylines(frame, [pts], True, (255, 255, 0), 3, cv2.LINE_AA)

        pad = int(0.5 * max(x2 - x1, y2 - y1))
        tile = frame[max(0, y1 - pad):min(frame.shape[0], y2 + pad // 2),
                     max(0, x1 - pad):min(frame.shape[1], x2 + pad)]
        if tile.size == 0:
            continue
        shown = iou if iou_by_frame is None else float(iou_by_frame.get(fi, iou))
        tiles.append((cv2.cvtColor(tile, cv2.COLOR_BGR2RGB),
                      float(r.get("t_video_s", np.nan)), shown))

    if not tiles:
        return
    fig = new_figure((3.4 * len(tiles), 4.5))
    for i, (img, t, iou) in enumerate(tiles, 1):
        ax = fig.add_subplot(1, len(tiles), i)
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_title(f"t = {t:.0f}s     overlap {iou * 100:.1f}%",
                     fontsize=9.5, color=INK_2, pad=6)
    med = scores["iou"].median() * 100 if not scores.empty else float("nan")
    fig.suptitle(f"{stem} — reconstruction checked against the real frames "
                 f"(median overlap {med:.1f}%)",
                 fontsize=13, color=INK, x=0.008, ha="left", y=0.97)
    fig.text(0.008, 0.905, "cyan = the reconstructed outline, drawn back onto the "
             "frame it was built from. This checks the FRONT view only — a "
             "silhouette cannot test the depth model.",
             fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.88))
    fig.savefig(out_png, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_3d(mesh, stem, depth_model, out_png):
    v, f = mesh.vertices, mesh.faces
    fig = new_figure((13, 4.8))
    for i, (elev, azim, name) in enumerate(
            [(14, -72, "front"), (12, -20, "three-quarter"), (60, -60, "above")], 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.plot_trisurf(v[:, 0], v[:, 1], f, v[:, 2], color="0.42",
                        edgecolor="none", shade=True)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect(tuple(mesh.extents))
        ax.set_axis_off()
        ax.set_title(name, fontsize=9.5, color=INK_2)
    e = mesh.extents
    fig.suptitle(f"{stem} — reconstructed solid   "
                 f"{e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f} mm (W × D × H)",
                 fontsize=13, color=INK, x=0.008, ha="left", y=0.97)
    fig.text(0.008, 0.915, f"depth model: {depth_model}", fontsize=8.5,
             color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    fig.savefig(out_png, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------ driver

def process_video(video_cfg: dict, cfg: dict, depth_model: str,
                  do_check: bool) -> None:
    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    stem = video_path.stem
    print(f"[09] {stem}: reconstructing layer by layer")

    frames = usable_frames(out_dir, cfg)
    if len(frames) < 20:
        print(f"  only {len(frames)} usable frames — skipping")
        return
    print(f"  {len(frames)} usable frames")

    masks_dir = out_dir / "masks"
    prof = build_profile(frames, masks_dir)
    if prof is None:
        print("  could not build a profile — skipping")
        return

    depth = depth_for(prof, depth_model)
    sections = cross_sections(prof, depth)
    vol_mm3 = hull_volume_mm3(sections, prof.grid_mm)

    print(f"  height        {prof.height_mm:6.1f} mm  "
          f"({len(sections)} layers measured)")
    print(f"  max width     {prof.max_width_mm:6.1f} mm")
    print(f"  tube diameter {tube_diameter(prof):6.1f} mm  "
          f"(measured at the top, where one tube is present)")
    print(f"  depth model   {depth_model} -> {depth.min():.1f}–{depth.max():.1f} mm")
    print(f"  solid hull    {vol_mm3 / 1000:6.2f} cm³")

    # both depth models, so the assumption's cost is explicit
    other = "axisymmetric" if depth_model == "planar" else "planar"
    try:
        alt = hull_volume_mm3(cross_sections(prof, depth_for(prof, other)),
                              prof.grid_mm)
        print(f"                {alt / 1000:6.2f} cm³ if depth model were "
              f"'{other}'  ({alt / max(vol_mm3, 1e-9):.2f}x)")
    except ValueError:
        pass

    check = None
    if do_check:
        pa, pb = split_half(frames, masks_dir)
        stats = compare(pa, pb)
        if stats:
            lo = max(pa.z_mm.min(), pb.z_mm.min())
            hi = min(pa.z_mm.max(), pb.z_mm.max())
            zz = np.arange(lo, hi + 1e-9, pa.grid_mm)
            check = {"z": zz,
                     "a": np.interp(zz, pa.z_mm, pa.width_mm),
                     "b": np.interp(zz, pb.z_mm, pb.width_mm),
                     "stats": stats}
            print(f"  repeatability: two independent halves of the frames "
                  f"differ by {stats['width_mean_abs_diff_mm']:.2f} mm on "
                  f"average ({stats['width_p95_abs_diff_mm']:.2f} mm at p95), "
                  f"height by {abs(stats['height_diff_mm']):.2f} mm")

    volume = build_volume(prof, depth)
    if volume is None:
        print("  empty volume — skipping mesh")
        return
    mesh = mesh_from_volume(volume, prof.grid_mm)
    mesh.export(out_dir / "reconstruction.ply")
    mesh.export(out_dir / "reconstruction.obj")
    e = mesh.extents
    print(f"  mesh          {e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f} mm "
          f"(W×D×H), watertight={mesh.is_watertight}, "
          f"{len(mesh.faces):,} faces")

    scores = agreement_scores(prof, frames, masks_dir)
    if not scores.empty:
        print(f"  agreement     {scores.iou.median() * 100:5.1f}% median overlap "
              f"with the observed frames "
              f"({scores.iou.quantile(.05) * 100:.0f}% at the 5th percentile, "
              f"n={len(scores)})")
        print("                (front view only — a silhouette cannot test depth)")

    fig_profile(prof, sections, check, stem, depth_model,
                out_dir / "reconstruction.png")
    fig_check(out_dir, video_path, prof, frames, scores, stem,
              out_dir / "reconstruction_check.png")
    fig_3d(mesh, stem, depth_model, out_dir / "reconstruction_3d.png")

    with pd.ExcelWriter(out_dir / "reconstruction.xlsx") as xl:
        sections.to_excel(xl, sheet_name="Layers", index=False)
        pd.DataFrame([{
            "video": stem, "height_mm": prof.height_mm,
            "max_width_mm": prof.max_width_mm,
            "tube_diameter_mm": tube_diameter(prof),
            "depth_model": depth_model,
            "solid_hull_volume_mm3": vol_mm3,
            "layers_measured": len(sections),
            "frames_used": len(frames),
            "mesh_w_mm": e[0], "mesh_d_mm": e[1], "mesh_h_mm": e[2],
            "watertight": mesh.is_watertight,
            "median_overlap_pct": (float(scores.iou.median() * 100)
                                   if not scores.empty else np.nan),
            **({"repeatability_mean_abs_diff_mm":
                check["stats"]["width_mean_abs_diff_mm"]} if check else {}),
        }]).to_excel(xl, sheet_name="Summary", index=False)

    print(f"  -> reconstruction.png, reconstruction_check.png, "
          f"reconstruction_3d.png, reconstruction.ply/.obj, "
          f"reconstruction.xlsx in {out_dir}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--depth", default="planar",
                    help="'planar' (constant depth, default), 'axisymmetric' "
                         "(depth = width), or a number in mm")
    ap.add_argument("--no-check", action="store_true",
                    help="skip the split-half repeatability check (2x faster)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for video_cfg in cfg["videos"]:
        if args.video and args.video not in video_cfg["path"]:
            continue
        process_video(video_cfg, cfg, args.depth, not args.no_check)


if __name__ == "__main__":
    main()
