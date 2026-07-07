
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.config import load_config, video_output_dir

MAX_LAG_S = 120


def load_sensors(cfg: dict) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """1 Hz IMU (RMS accel, mean gyro) and GPS via the code/app parsers."""
    app_dir = cfg["sensors"]["app_dir"]
    sys.path.insert(0, app_dir)
    from gps_parser import GPS_PARSER
    from imu_parser import IMU_PARSER

    imu = None
    mcap_path = cfg["sensors"].get("mcap_path")
    if mcap_path and Path(mcap_path).exists():
        raw = pd.DataFrame(IMU_PARSER(mcap_path).parse())
        raw["t"] = pd.to_datetime(raw["datetime"], format="%Y-%m-%d %H:%M:%S UTC",
                                  utc=True)
        raw["accel_mag"] = np.sqrt(raw.linear_acceleration_x ** 2
                                   + raw.linear_acceleration_y ** 2
                                   + raw.linear_acceleration_z ** 2)
        g = raw.groupby("t")
        imu = pd.DataFrame({
            "accel_rms": g["accel_mag"].apply(
                lambda v: float(np.sqrt(np.mean((v - v.mean()) ** 2)))),
            "accel_z_rms": g["linear_acceleration_z"].apply(
                lambda v: float(np.sqrt(np.mean((v - v.mean()) ** 2)))),
            "gyro_mag_mean": g[["angular_velocity_x", "angular_velocity_y",
                                "angular_velocity_z"]].apply(
                lambda d: float(np.linalg.norm(d, axis=1).mean())),
            "pitch_mean": g["pitch"].mean(),
        }).reset_index()
        print(f"[11] IMU: {imu.t.min()} .. {imu.t.max()} ({len(imu)} s)")
    else:
        print("[11] no IMU mcap configured/found — skipping IMU fusion")

    gps = None
    gpx_path = cfg["sensors"].get("gpx_path")
    if gpx_path and Path(gpx_path).exists():
        gps = pd.DataFrame(GPS_PARSER(gpx_path).parse())
        gps["t"] = pd.to_datetime(gps["datetime"], utc=True)
        dt = gps["t"].diff().dt.total_seconds()
        gps["speed_mps"] = (gps["distance_covered"] / dt).replace(
            [np.inf, -np.inf], np.nan)
        gps = gps[["t", "latitude", "longitude", "elevation",
                   "distance_covered", "speed_mps"]]
        print(f"[11] GPS: {gps.t.min()} .. {gps.t.max()} ({len(gps)} points)")
    return imu, gps


def per_second_features(out_dir: Path, start_utc: pd.Timestamp,
                        hz: float) -> pd.DataFrame:
    frames = pd.read_parquet(out_dir / "frames.parquet")
    df = frames[["frame_idx", "t_video_s", "blur_score", "is_blurry"]].copy()

    def maybe(name: str, cols: list[str]):
        p = out_dir / name
        if not p.exists():
            return None
        d = pd.read_parquet(p)
        keep = ["frame_idx"] + [c for c in cols if c in d.columns]
        return d[keep]

    for name, cols in [
        ("stabilization.parquet", ["residual_px", "bed_dy"]),
        ("heights.parquet", ["height_mm", "width_mm", "centroid_x_px"]),
        ("nozzle_gap.parquet", ["gap_mm", "gap_mm_smooth", "measuring"]),
        ("defects.parquet", ["roughness_px", "stringing", "blob_z"]),
    ]:
        d = maybe(name, cols)
        if d is not None:
            df = df.merge(d, on="frame_idx", how="left")

    layers_p = out_dir / "layers.parquet"
    if layers_p.exists():
        layers = pd.read_parquet(layers_p)
        df["layer_idx"] = np.nan
        for _, l in layers.iterrows():
            df.loc[df.frame_idx.between(l.start_frame, l.end_frame),
                   "layer_idx"] = l.layer_idx

    df["t"] = start_utc + pd.to_timedelta(df["t_video_s"], unit="s")
    df = df.set_index("t").resample(f"{1/hz:.3f}s").agg("mean", numeric_only=True)
    return df.reset_index()


def find_clock_offset(feat: pd.DataFrame, imu: pd.DataFrame) -> float | None:
    """Cross-correlate per-second shake residual with IMU accel RMS; returns
    seconds to ADD to the video clock (positive = video clock was early)."""
    a = feat.set_index("t")["residual_px"].dropna()
    if a.empty:
        return None
    b = imu.set_index("t")["accel_rms"]
    grid = pd.date_range(min(a.index.min(), b.index.min()),
                         max(a.index.max(), b.index.max()), freq="1s")
    av = a.reindex(grid, method="nearest", tolerance="1s").to_numpy()
    bv = b.reindex(grid, method="nearest", tolerance="1s").to_numpy()

    def z(v):
        v = np.where(np.isnan(v), np.nanmean(v), v)
        return (v - v.mean()) / (v.std() + 1e-9)

    av, bv = z(av), z(bv)
    lags = np.arange(-MAX_LAG_S, MAX_LAG_S + 1)
    corr = [np.nanmean(av[max(0, -k):len(av) - max(0, k)]
                       * bv[max(0, k):len(bv) - max(0, -k)]) for k in lags]
    best = int(lags[int(np.nanargmax(corr))])
    peak = float(np.nanmax(corr))
    print(f"[11] clock offset: {best:+d}s (corr {peak:.2f})"
          + ("" if peak > 0.2 else " — WEAK, applying anyway; verify sync.png"))
    return float(best)


def process_video(video_cfg: dict, cfg: dict, imu, gps) -> None:
    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    start_utc = pd.Timestamp(video_cfg["start_time_utc"], tz="UTC")
    hz = cfg["timeline"]["resample_hz"]

    feat = per_second_features(out_dir, start_utc, hz)

    offset = None
    if imu is not None:
        overlap = (feat.t.min() <= imu.t.max()) and (imu.t.min() <= feat.t.max())
        if overlap:
            offset = find_clock_offset(feat, imu)
            if offset:
                feat["t"] = feat["t"] + pd.to_timedelta(offset, unit="s")
        else:
            print(f"[11] WARNING: IMU does not overlap video window "
                  f"({feat.t.min()} .. {feat.t.max()}) — check mcap_path")
    for sensor in (imu, gps):
        if sensor is not None:
            feat = pd.merge_asof(feat.sort_values("t"), sensor.sort_values("t"),
                                 on="t", tolerance=pd.Timedelta("2s"),
                                 direction="nearest")

    feat.to_parquet(out_dir / "timeline.parquet")
    feat.to_excel(out_dir / "timeline.xlsx", index=False)

    if imu is not None and "accel_rms" in feat:
        fig, ax1 = plt.subplots(figsize=(14, 4))
        ax1.plot(feat.t, feat.residual_px, "b-", lw=0.8, label="shake residual (px)")
        ax2 = ax1.twinx()
        ax2.plot(feat.t, feat.accel_rms, "r-", lw=0.8, alpha=0.7,
                 label="IMU accel RMS")
        ax1.set_title(f"{video_path.stem}: video shake vs IMU "
                      f"(offset {offset or 0:+.0f}s)")
        fig.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(out_dir / "sync.png", dpi=130)

        cols = [c for c in ["roughness_px", "stringing", "blob_z", "gap_mm_smooth",
                            "residual_px"] if c in feat]
        if cols:
            fig, axes = plt.subplots(len(cols), 1, figsize=(14, 2.2 * len(cols)),
                                     sharex=True)
            axes = np.atleast_1d(axes)
            for ax, c in zip(axes, cols):
                ax.plot(feat.t, feat[c], ".", ms=2)
                ax.set_ylabel(c)
                axb = ax.twinx()
                axb.plot(feat.t, feat.accel_rms, "r-", lw=0.5, alpha=0.4)
            axes[0].set_title(f"{video_path.stem}: features vs road vibration (red)")
            fig.tight_layout()
            fig.savefig(out_dir / "correlation.png", dpi=130)
            corr = feat[cols + ["accel_rms"]].corr()["accel_rms"].drop("accel_rms")
            print(f"[11] Pearson r vs accel RMS:\n{corr.round(3).to_string()}")

    print(f"[11] {video_path.stem}: -> {out_dir/'timeline.parquet'} / .xlsx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    imu, gps = load_sensors(cfg)
    for video_cfg in cfg["videos"]:
        if args.video and args.video not in video_cfg["path"]:
            continue
        process_video(video_cfg, cfg, imu, gps)


if __name__ == "__main__":
    main()
