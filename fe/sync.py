"""Putting video time on the wall clock, and the wall clock on the road.

Three clocks have to be reconciled before anything can be called
"synchronized":

  * **video time** — seconds from the start of an MP4. Exact, but its zero
    point is only as good as ``videos[].start_time_utc`` in config.yaml,
    because the MP4 creation_time tags in this dataset are unreliable.
  * **IMU time** — ROS 2 header stamps, true UTC.
  * **GPS time** — GPX point timestamps, true UTC.

The trick that ties them together: the camera is bolted to the same truck as
the IMU, so the *residual shake* left over after stabilization is a direct
optical measurement of road vibration. Cross-correlating that against IMU
acceleration recovers the video's true clock offset to about a second, which
is far better than the hand-entered start time.

Everything degrades gracefully: with no sensor logs you still get UTC
timestamps from ``start_time_utc``, just without the refinement or the road
context.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

MAX_LAG_S = 120          # widest clock error the cross-correlation searches
GOOD_CORR = 0.20         # below this the offset is not trustworthy


def load_sensors(cfg: dict) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """1 Hz IMU (RMS accel, mean gyro, pitch) and GPS, via the parsers in
    ``sensors.app_dir``. Returns (imu, gps); either may be None."""
    app_dir = cfg["sensors"].get("app_dir")
    if app_dir and app_dir not in sys.path:
        sys.path.insert(0, app_dir)

    imu = None
    mcap_path = cfg["sensors"].get("mcap_path")
    if mcap_path and Path(mcap_path).exists():
        from imu_parser import IMU_PARSER
        raw = pd.DataFrame(IMU_PARSER(mcap_path).parse())
        raw["t"] = pd.to_datetime(raw["datetime"],
                                  format="%Y-%m-%d %H:%M:%S UTC", utc=True)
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
        print(f"[sync] IMU: {imu.t.min()} .. {imu.t.max()} ({len(imu)} s)")
    elif mcap_path:
        print(f"[sync] IMU log not found ({mcap_path}) — no road context")

    gps = None
    gpx_path = cfg["sensors"].get("gpx_path")
    if gpx_path and Path(gpx_path).exists():
        from gps_parser import GPS_PARSER
        gps = pd.DataFrame(GPS_PARSER(gpx_path).parse())
        gps["t"] = pd.to_datetime(gps["datetime"], utc=True)
        dt = gps["t"].diff().dt.total_seconds()
        gps["speed_mps"] = (gps["distance_covered"] / dt).replace(
            [np.inf, -np.inf], np.nan)
        gps = gps[["t", "latitude", "longitude", "elevation",
                   "distance_covered", "speed_mps"]]
        print(f"[sync] GPS: {gps.t.min()} .. {gps.t.max()} ({len(gps)} points)")
    elif gpx_path:
        print(f"[sync] GPS log not found ({gpx_path}) — no speed/position")

    return imu, gps


def find_clock_offset(feat: pd.DataFrame, imu: pd.DataFrame,
                      signal: str = "residual_px") -> tuple[float | None, float]:
    """Cross-correlate the video's shake signal against IMU accel RMS.

    Returns ``(offset_s, peak_correlation)`` where offset_s is the number of
    seconds to ADD to the video clock (positive = the video clock was early).
    """
    if imu is None or signal not in feat.columns:
        return None, float("nan")
    a = feat.set_index("t")[signal].dropna()
    if a.empty:
        return None, float("nan")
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
    best = float(lags[int(np.nanargmax(corr))])
    peak = float(np.nanmax(corr))
    return best, peak


class VideoClock:
    """Maps video seconds to UTC, with the IMU-refined offset when available.

    ``quality`` is one of:
      ``imu_locked``   offset refined by cross-correlation, correlation good
      ``imu_weak``     offset refined but the correlation peak is weak
      ``config_only``  no IMU; timestamps rest on start_time_utc alone
    """

    def __init__(self, start_utc: pd.Timestamp, offset_s: float = 0.0,
                 corr: float = float("nan"), quality: str = "config_only"):
        self.start_utc = start_utc
        self.offset_s = offset_s
        self.corr = corr
        self.quality = quality

    @classmethod
    def build(cls, video_cfg: dict, feat: pd.DataFrame | None = None,
              imu: pd.DataFrame | None = None) -> "VideoClock":
        start = pd.Timestamp(video_cfg["start_time_utc"], tz="UTC")
        if feat is None or imu is None:
            return cls(start)
        probe = feat.copy()
        probe["t"] = start + pd.to_timedelta(probe["t_video_s"], unit="s")
        offset, corr = find_clock_offset(probe, imu)
        if offset is None:
            return cls(start)
        quality = "imu_locked" if corr >= GOOD_CORR else "imu_weak"
        return cls(start, offset, corr, quality)

    def to_utc(self, t_video_s) -> pd.Series:
        return self.start_utc + pd.to_timedelta(
            np.asarray(t_video_s, dtype=float) + self.offset_s, unit="s")

    def describe(self) -> str:
        if self.quality == "config_only":
            return (f"video t=0 -> {self.start_utc:%Y-%m-%d %H:%M:%S} UTC "
                    "(from config.yaml; no IMU to refine it)")
        return (f"video t=0 -> {self.to_utc(0.0):%Y-%m-%d %H:%M:%S} UTC "
                f"(IMU-refined {self.offset_s:+.0f}s, corr {self.corr:.2f}"
                f"{'' if self.quality == 'imu_locked' else ' — WEAK'})")


def attach_road_context(events: pd.DataFrame, imu: pd.DataFrame | None,
                        gps: pd.DataFrame | None,
                        on: str = "t_utc") -> pd.DataFrame:
    """Join road conditions onto each event at the moment it started."""
    if events.empty:
        return events
    out = events.sort_values(on)
    for sensor, cols in ((imu, ["accel_rms", "gyro_mag_mean", "pitch_mean"]),
                         (gps, ["speed_mps", "latitude", "longitude"])):
        if sensor is None:
            continue
        keep = ["t"] + [c for c in cols if c in sensor.columns]
        out = pd.merge_asof(out, sensor[keep].sort_values("t"),
                            left_on=on, right_on="t",
                            tolerance=pd.Timedelta("2s"), direction="nearest")
        out = out.drop(columns=["t"])
    if "speed_mps" in out.columns:
        out["speed_kph"] = out["speed_mps"] * 3.6
    return out.reset_index(drop=True)
