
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
from fe.sync import GOOD_CORR, find_clock_offset, load_sensors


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
        ("defect_signals.parquet", ["roughness_px", "wobble_px", "stringing"]),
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
            offset, corr = find_clock_offset(feat, imu)
            if offset is not None:
                print(f"[11] clock offset: {offset:+.0f}s (corr {corr:.2f})"
                      + ("" if corr > GOOD_CORR
                         else " — WEAK, applying anyway; verify sync.png"))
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
    # Excel cannot hold tz-aware datetimes; the column stays UTC, just naive
    for_excel = feat.copy()
    for_excel["t"] = for_excel["t"].dt.tz_localize(None)
    for_excel.to_excel(out_dir / "timeline.xlsx", index=False)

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

        cols = [c for c in ["roughness_px", "wobble_px", "stringing", "gap_mm_smooth",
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
