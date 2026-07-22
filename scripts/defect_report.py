"""[13] Name the defects, timestamp them, and explain them in pictures.

Reads defect_signals.parquet (stage 10), applies the defect catalogue in
fe/defect_events.py, puts every event on the wall clock via fe/sync.py, joins
road conditions when sensor logs exist, and produces a visual report:

    defect_report.html    open this — everything, in reading order
    defect_report.pdf     the same figures, print/appendix ready
    defect_overview.png   1. how many defects, of what kind, how much was visible
    defect_timeline.png   2. when they happened, against print height and road
    defect_signals.png    3. the evidence: every signal against its threshold
    defect_frames.png     4. the actual video frames at the worst moments
    defect_report.xlsx    the numeric record (Events / Summary / Signals)

Fast — seconds, no video decode except the handful of evidence frames — so
thresholds can be tuned freely without re-running stage 10.

    python scripts/defect_report.py --video 3.54pm
    python scripts/defect_report.py --video 3.54pm --no-frames
"""

import argparse
import base64
import html
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.config import load_config, video_output_dir
from fe.defect_events import (CATALOG, adaptive_thresholds, coverage,
                              derive_signals, detect_all, exceedance_series)
from fe.plotstyle import (AXIS, GRID, INK, INK_2, MUTED, SERIES, SEVERITIES,
                          SEVERITY_COLOR, SEVERITY_ICON, SEVERITY_ORDER,
                          SURFACE, footer, new_figure, severity_handles,
                          style_ax, title)
from fe.sync import VideoClock, attach_road_context, load_sensors

MAX_EVIDENCE_FRAMES = 6
MIN_COVERAGE = 0.35        # below this a defect is "weak evidence", not "clean"


# ============================================================ figure 1: overview

def fig_overview(sig, events, summary, stem, clock):
    """The answer in one picture: what was found, and what could be seen.

    The right-hand panel is the honest half. A defect with no events and 5%
    coverage was not absent, it was invisible, and a report that shows only
    counts silently upgrades "could not look" into "nothing wrong".
    """
    fig = new_figure((13, 6.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.32,
                          left=0.17, right=0.965, top=0.77, bottom=0.12)
    names = [d.label for d in CATALOG]
    y = np.arange(len(CATALOG))

    # --- left: counts by type, split by severity
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid_axis="x")
    left = np.zeros(len(CATALOG))
    for sev in SEVERITIES:
        counts = np.array([
            0 if events.empty else
            int(((events["defect"] == d.key) & (events["severity"] == sev)).sum())
            for d in CATALOG], float)
        ax.barh(y, counts, left=left, height=0.62, color=SEVERITY_COLOR[sev],
                lw=1.6, edgecolor=SURFACE, zorder=3)
        left += counts

    for i, total in enumerate(left):
        if total > 0:
            ax.text(total + max(left) * 0.02, i, f"{int(total)}", va="center",
                    fontsize=9.5, color=INK_2, fontweight="bold")
        else:
            cov = summary.iloc[i]["coverage_pct"] / 100
            msg = "none" if cov >= MIN_COVERAGE else "not measurable"
            ax.text(max(left) * 0.02 if max(left) else 0.02, i, msg, va="center",
                    fontsize=8, color=MUTED, style="italic")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5, color=INK_2)
    ax.invert_yaxis()
    ax.set_xlabel("number of separate occurrences", fontsize=9, color=INK_2)
    ax.set_xlim(0, max(3.0, max(left) * 1.18))
    title(ax, "What was found",
          "each bar is one defect type; colour is severity")
    present = set() if events.empty else set(events["severity"])
    if present:
        ax.legend(handles=severity_handles(present), fontsize=8.5, frameon=False,
                  labelcolor=INK_2, loc="upper right", ncol=1)

    # --- right: how much of the print each defect could actually be judged on
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax)
    style_ax(ax2, grid_axis="x")
    cov = summary["coverage_pct"].to_numpy(float)
    colors = [SERIES[0] if c >= MIN_COVERAGE * 100 else MUTED for c in cov]
    ax2.barh(y, cov, height=0.62, color=colors, zorder=3)
    ax2.axvline(MIN_COVERAGE * 100, color=AXIS, lw=1, ls="-", zorder=2)
    for i, c in enumerate(cov):
        if c > 0:
            ax2.text(c + 2, i, f"{c:.0f}%", va="center", fontsize=8.5, color=INK_2)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("share of frames where this was measurable", fontsize=9,
                   color=INK_2)
    ax2.tick_params(labelleft=False, left=False)
    title(ax2, "What could be seen",
          "grey (under the 35% line) means the answer is 'unknown', not 'clean'")

    n = 0 if events.empty else len(events)
    counts = {s: (0 if events.empty else int((events["severity"] == s).sum()))
              for s in SEVERITIES}
    head = (f"{stem} — {n} defect(s): "
            + ", ".join(f"{counts[s]} {s}" for s in SEVERITIES))
    fig.suptitle(head, fontsize=14, color=INK, x=0.008, ha="left", y=0.965)
    fig.text(0.008, 0.915, clock.describe(), fontsize=8.5, color=MUTED, ha="left")
    footer(fig, "Figure 1 — overview. Severity = how far past its threshold the "
                "worst moment of the event got (minor <1.5x, major <2.5x, critical >=2.5x).")
    return fig


# ============================================================ figure 2: timeline

def fig_timeline(sig, events, clock, stem, imu):
    """When each defect happened, against what the object was doing.

    Three stacked panels sharing one x-axis rather than two y-scales on one
    plot: print height, defect lanes, and road vibration are three different
    quantities and overlaying them would imply a correlation set by scaling.
    """
    lanes = list(CATALOG)          # every defect gets a lane, even empty ones
    n_panels = 2 + (1 if imu is not None else 0)
    heights = [1.9, max(1.7, 0.33 * len(lanes))] + ([1.15] if imu is not None else [])

    fig = new_figure((13, sum(heights) + 1.5))
    axes = fig.subplots(n_panels, 1, sharex=True,
                        gridspec_kw={"height_ratios": heights})
    axes = np.atleast_1d(axes)
    for ax in axes:
        style_ax(ax)

    t_max = float(sig["t_video_s"].max())

    # --- panel 1: the object
    ax = axes[0]
    v = sig[sig["valid"]] if "valid" in sig else sig
    ax.plot(v["t_video_s"], v["height_mm"], ".", ms=1.4, alpha=0.28, color=MUTED,
            label="measured, frame by frame")
    if "height_smooth_mm" in sig:
        ax.plot(sig["t_video_s"], sig["height_smooth_mm"], "-", lw=2,
                color=SERIES[0], label="filtered height")
    ax.set_ylabel("object height\n(mm)", fontsize=9, color=INK_2)
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK_2)
    title(ax, f"{stem} — when the defects happened",
          "gaps in the trace are moments the object could not be tracked")

    # --- panel 2: defect lanes
    ax = axes[1]
    ax.set_ylim(-0.5, len(lanes) - 0.5)
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels([d.label for d in lanes], fontsize=8.5, color=INK_2)
    ax.invert_yaxis()
    ax.grid(False, axis="y")

    for row, spec in enumerate(lanes):
        cov = coverage(sig, spec)
        ax.add_patch(plt.Rectangle((0, row - 0.28), t_max, 0.56,
                                   facecolor=GRID, alpha=0.55, lw=0))
        if cov <= 0:
            msg = "not measured in this recording"
        elif cov < MIN_COVERAGE:
            msg = f"weak evidence — measurable in only {cov * 100:.0f}% of frames"
        else:
            continue
        ax.text(t_max * 0.5, row, msg, fontsize=7.5, color=MUTED,
                ha="center", va="center", style="italic")

    lane_row = {d.key: i for i, d in enumerate(lanes)}
    for _, e in events.iterrows():
        row = lane_row.get(e["defect"])
        if row is None:
            continue
        width = max(float(e["duration_s"]), t_max * 0.004)
        ax.add_patch(plt.Rectangle((e["start_t_video_s"], row - 0.28), width, 0.56,
                                   facecolor=SEVERITY_COLOR[e["severity"]],
                                   lw=0, zorder=3))
    present = set() if events.empty else set(events["severity"])
    if present:
        ax.legend(handles=severity_handles(present), loc="upper right",
                  fontsize=8, frameon=False, ncol=3, labelcolor=INK_2,
                  bbox_to_anchor=(1.0, 1.11))

    # --- panel 3: the road
    if imu is not None:
        ax = axes[2]
        road = pd.merge_asof(
            pd.DataFrame({"t": clock.to_utc(sig["t_video_s"])}).sort_values("t"),
            imu[["t", "accel_rms"]].sort_values("t"), on="t",
            tolerance=pd.Timedelta("2s"), direction="nearest")
        ax.plot(sig["t_video_s"].to_numpy(), road["accel_rms"].to_numpy(),
                "-", lw=1.2, color=SERIES[0])
        ax.set_ylabel("road vibration\n(IMU accel RMS)", fontsize=9, color=INK_2)

    axes[-1].set_xlabel("time into recording (seconds)", fontsize=9, color=INK_2)
    axes[-1].set_xlim(0, t_max)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    footer(fig, "Figure 2 — timeline. " + clock.describe())
    return fig


# ============================================================ figure 3: evidence

def fig_signals(sig, events, thresholds, stem):
    """Every measured signal against the threshold that judged it.

    This is the figure that makes the report auditable: the quantity plotted is
    exactly the quantity the detector compared with the line, so a reader can
    see for themselves why each event was or was not called.
    """
    specs = [d for d in CATALOG if coverage(sig, d) > 0]
    if not specs:
        return None
    n = len(specs)
    fig = new_figure((13, 1.55 * n + 1.5))
    axes = fig.subplots(n, 1, sharex=True)
    axes = np.atleast_1d(axes)
    t = sig["t_video_s"].to_numpy(float)

    for ax, spec in zip(axes, specs):
        style_ax(ax)
        exc = exceedance_series(sig, spec)
        thr = thresholds.get(spec.key, spec.threshold)
        ax.plot(t, exc.to_numpy(float), "-", lw=0.6, color=SERIES[0], alpha=0.55,
                zorder=3)
        ax.axhline(thr, color=AXIS, lw=1.2, zorder=4)
        # opaque backing so the label stays legible over a dense trace
        ax.annotate(f"threshold {thr:g} {spec.units}", xy=(1, thr),
                    xycoords=("axes fraction", "data"), xytext=(-4, 4),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=7.5, color=INK_2, zorder=5,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))

        mine = events[events["defect"] == spec.key] if not events.empty else events
        for _, e in mine.iterrows():
            ax.axvspan(e["start_t_video_s"],
                       max(e["end_t_video_s"], e["start_t_video_s"] + t.max() * 0.005),
                       color=SEVERITY_COLOR[e["severity"]], alpha=0.45, lw=0, zorder=1)

        unit = "z-score" if spec.threshold_kind == "relative" else spec.units
        ax.set_ylabel(f"{spec.label}\n({unit})", fontsize=8, color=INK_2)
        finite = exc.replace([np.inf, -np.inf], np.nan).dropna()
        if len(finite):
            hi = max(float(finite.quantile(0.999)), thr * 1.35)
            lo = min(float(finite.quantile(0.005)), 0.0)
            ax.set_ylim(lo - abs(hi) * 0.06, hi)
        if len(mine) == 0:
            ax.annotate("no events", xy=(0.004, 0.88), xycoords="axes fraction",
                        fontsize=7.5, color=MUTED, style="italic", zorder=5,
                        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))

    axes[-1].set_xlabel("time into recording (seconds)", fontsize=9, color=INK_2)
    axes[-1].set_xlim(0, float(t.max()))
    title(axes[0], f"{stem} — the evidence behind every decision",
          "each trace is what the detector actually thresholded; shaded bands "
          "are the events it called")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    footer(fig, "Figure 3 — signal evidence. Relative signals are z-scores "
                "against a local (±30 s) baseline, so slow drift is not a defect.")
    return fig


# ============================================================ figure 4: frames

def fig_frames(out_dir: Path, video_path: Path, sig, events, stem):
    """The worst moments, as they actually looked.

    Numbers convince nobody on their own. These are the real frames, stabilized
    and cropped to the object, with the segmentation outline drawn so a reader
    can confirm the detector was looking at the part and not at scenery.
    """
    if events.empty or not video_path.exists():
        return None
    try:
        import cv2
        from fe.io_video import read_frame
        from fe.stabilize import warp_frame
    except Exception:
        return None

    seg_path = out_dir / "segmentation.parquet"
    if not seg_path.exists():
        return None
    seg = pd.read_parquet(seg_path).set_index("frame_idx")
    stab_path = out_dir / "stabilization.parquet"
    stab = (pd.read_parquet(stab_path).set_index("frame_idx")
            if stab_path.exists() else None)

    picks = events.head(MAX_EVIDENCE_FRAMES)
    tiles = []
    for _, e in picks.iterrows():
        fi = int(e["peak_frame"])
        if fi not in seg.index:
            continue
        r = seg.loc[fi]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        try:
            frame = read_frame(video_path, fi)
        except Exception:
            continue
        if stab is not None and fi in stab.index and bool(stab.loc[fi, "ok"]):
            s = stab.loc[fi]
            frame = warp_frame(frame, np.array([[s.m0, s.m1, s.m2],
                                                [s.m3, s.m4, s.m5]]))
        if pd.isna(r.get("printed_object_x1")):
            continue
        x1, y1 = int(r.printed_object_x1), int(r.printed_object_y1)
        x2, y2 = int(r.printed_object_x2), int(r.printed_object_y2)

        # draw the segmentation outline so the reader can check the tracking
        mf = r.get("object_mask_file")
        if isinstance(mf, str):
            crop = cv2.imread(str(out_dir / "masks" / mf), cv2.IMREAD_GRAYSCALE)
            if crop is not None:
                px1, py1 = max(0, x1 - 10), max(0, y1 - 10)
                if crop.shape == (min(frame.shape[0], y2 + 10) - py1,
                                  min(frame.shape[1], x2 + 10) - px1):
                    cnts, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(frame, cnts, -1, (255, 255, 0), 3,
                                     offset=(px1, py1))

        pad = int(0.55 * max(x2 - x1, y2 - y1))
        cy1, cy2 = max(0, y1 - pad), min(frame.shape[0], y2 + pad // 2)
        cx1, cx2 = max(0, x1 - pad), min(frame.shape[1], x2 + pad)
        tile = frame[cy1:cy2, cx1:cx2]
        if tile.size == 0:
            continue
        tiles.append((cv2.cvtColor(tile, cv2.COLOR_BGR2RGB), e))

    if not tiles:
        return None

    ncol = min(3, len(tiles))
    nrow = int(np.ceil(len(tiles) / ncol))
    fig = new_figure((4.3 * ncol, 4.75 * nrow + 0.9))
    for i, (img, e) in enumerate(tiles):
        ax = fig.add_subplot(nrow, ncol, i + 1)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(SEVERITY_COLOR[e["severity"]])
            sp.set_linewidth(2.5)
        utc = (f"{e['t_utc']:%H:%M:%S} UTC" if pd.notna(e.get("t_utc")) else "")
        ax.set_title(f"{SEVERITY_ICON[e['severity']]} {e['label']}\n"
                     f"t = {e['start_t_video_s']:.1f}s   {utc}",
                     fontsize=9.5, color=INK, pad=6)
    fig.suptitle(f"{stem} — the worst moments, as they looked",
                 fontsize=13, color=INK, x=0.008, ha="left", y=0.985)
    fig.tight_layout(rect=(0, 0.03, 1, 0.945), h_pad=3.0)
    footer(fig, "Figure 4 — evidence frames. Stabilized and cropped to the part; "
                "cyan outline is the segmentation the measurements came from.")
    return fig


# ============================================================ tables & summary

def build_summary(sig, events, thresholds, notes) -> pd.DataFrame:
    rows = []
    for spec in CATALOG:
        cov = coverage(sig, spec)
        mine = events[events["defect"] == spec.key] if not events.empty else events
        if cov <= 0:
            verdict = "not measurable — this signal is missing"
        elif cov < MIN_COVERAGE:
            verdict = f"weak evidence — only {cov * 100:.0f}% of frames measurable"
        elif mine.empty:
            verdict = "none detected"
        else:
            worst = mine.loc[mine["severity_ratio"].idxmax()]
            verdict = (f"{len(mine)} event(s); worst is {worst['severity']} "
                       f"at {worst['start_t_video_s']:.0f}s")
        rows.append({
            "defect": spec.key, "name": spec.label,
            "events": 0 if mine.empty else len(mine),
            "critical": 0 if mine.empty else int((mine["severity"] == "critical").sum()),
            "coverage_pct": round(cov * 100, 1),
            "threshold": thresholds.get(spec.key, spec.threshold),
            "units": spec.units, "basis": spec.threshold_kind,
            "verdict": verdict, "threshold_note": notes.get(spec.key, ""),
            "means": spec.means, "usual_cause": spec.cause,
        })
    return pd.DataFrame(rows)


def _event_rows(events) -> str:
    if events.empty:
        return ('<tr><td colspan="8" class="empty">No defects passed their '
                'detection thresholds.</td></tr>')
    out = []
    for _, e in events.iterrows():
        sev = e["severity"]
        utc = e["t_utc"].strftime("%H:%M:%S") if pd.notna(e.get("t_utc")) else "—"
        road = "—"
        if pd.notna(e.get("accel_rms")):
            road = f"{e['accel_rms']:.2f}"
            if pd.notna(e.get("speed_kph")):
                road += f" @ {e['speed_kph']:.0f} km/h"
        layer = "—" if pd.isna(e.get("layer_idx")) else int(e["layer_idx"])
        out.append(
            f'<tr><td><span class="pill" style="background:{SEVERITY_COLOR[sev]}">'
            f'{SEVERITY_ICON[sev]} {sev}</span></td>'
            f'<td>{html.escape(str(e["label"]))}</td>'
            f'<td class="num">{e["start_t_video_s"]:.1f}s</td>'
            f'<td class="num">{utc}</td>'
            f'<td class="num">{e["duration_s"]:.1f}s</td>'
            f'<td class="num">{layer}</td>'
            f'<td class="num">{e["peak_value"]:.2f}<span class="thr"> / '
            f'{e["threshold"]:.2f} {html.escape(e["units"])}</span></td>'
            f'<td class="num">{road}</td></tr>')
    return "\n".join(out)


def _b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode() if p and p.exists() else ""


def write_html(path: Path, stem, events, summary, clock, sig, figs, road_note):
    counts = {s: (0 if events.empty else int((events["severity"] == s).sum()))
              for s in SEVERITIES}
    valid_pct = 100 * sig["valid"].mean() if "valid" in sig else float("nan")
    dur = float(sig["t_video_s"].max())

    cards = "".join(
        f'<div class="card"><div class="cardnum" style="color:{SEVERITY_COLOR[s]}">'
        f'{counts[s]}</div><div class="cardlab">{SEVERITY_ICON[s]} {s}</div></div>'
        for s in SEVERITIES)

    blocks = []
    for key, heading, blurb in [
        ("overview", "1. What was found",
         "Left: how many separate occurrences of each defect. Right: how much of "
         "the print each defect could actually be judged on — a grey bar means "
         "&ldquo;unknown&rdquo;, not &ldquo;clean&rdquo;."),
        ("timeline", "2. When it happened",
         "The print height over time, the defect lanes beneath it, and the road "
         "vibration under that. Gaps in the height trace are moments the object "
         "could not be tracked."),
        ("signals", "3. Why — the evidence",
         "Each panel plots exactly the quantity the detector compared against its "
         "threshold line. Shaded bands are the events it called, so every "
         "decision in this report can be checked by eye."),
        ("frames", "4. What it looked like",
         "The real video frames at the worst moments, stabilized and cropped to "
         "the part. The cyan outline is the segmentation the measurements came "
         "from — if it does not hug the object, treat that event with caution."),
    ]:
        img = _b64(figs.get(key))
        if not img:
            continue
        blocks.append(
            f'<section><h2>{heading}</h2><p class="blurb">{blurb}</p>'
            f'<figure><img alt="{heading}" src="data:image/png;base64,{img}">'
            f'</figure></section>')

    srows = "\n".join(
        f'<tr><td><b>{html.escape(r["name"])}</b>'
        f'<div class="means">{html.escape(r["means"])}</div></td>'
        f'<td class="num">{r["events"]}</td>'
        f'<td class="num">{r["coverage_pct"]:.0f}%</td>'
        f'<td class="num">{r["threshold"]:.2f} {html.escape(r["units"])}'
        f'<div class="note">{html.escape(r["basis"])}</div></td>'
        f'<td>{html.escape(r["verdict"])}'
        + (f'<div class="note">⚙ {html.escape(r["threshold_note"])}</div>'
           if r["threshold_note"] else "")
        + f'<div class="note">Usual cause: {html.escape(r["usual_cause"])}</div></td></tr>'
        for _, r in summary.iterrows())

    path.write_text(f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(stem)} — print defect report</title>
<style>
  :root {{ color-scheme: light dark; }}
  * {{ box-sizing: border-box; }}
  body {{ font: 15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif;
         margin:0; padding:34px 26px 72px; background:#f9f9f7; color:{INK}; }}
  main {{ max-width:1180px; margin:0 auto; }}
  h1 {{ font-size:23px; margin:0 0 6px; letter-spacing:-.01em; }}
  h2 {{ font-size:16px; margin:0 0 6px; }}
  section {{ margin:38px 0; }}
  .sub {{ color:{MUTED}; font-size:13px; margin-bottom:20px; }}
  .blurb {{ color:{INK_2}; font-size:13.5px; margin:0 0 14px; max-width:82ch; }}
  .cards {{ display:flex; gap:12px; margin:20px 0; flex-wrap:wrap; }}
  .card {{ background:{SURFACE}; border:1px solid rgba(11,11,11,.10);
          border-radius:10px; padding:14px 24px; min-width:108px; }}
  .cardnum {{ font-size:31px; font-weight:600; line-height:1.1; }}
  .cardlab {{ color:{INK_2}; font-size:12px; text-transform:uppercase;
             letter-spacing:.05em; }}
  figure {{ margin:0; }}
  img {{ width:100%; height:auto; border:1px solid rgba(11,11,11,.10);
        border-radius:10px; background:{SURFACE}; }}
  .scroll {{ overflow-x:auto; -webkit-overflow-scrolling:touch; }}
  table {{ border-collapse:collapse; width:100%; min-width:720px;
          font-size:13.5px; background:{SURFACE}; border-radius:10px;
          overflow:hidden; }}
  th {{ text-align:left; font-weight:600; color:{INK_2}; font-size:11.5px;
       text-transform:uppercase; letter-spacing:.05em;
       border-bottom:1px solid {GRID}; padding:10px 12px; white-space:nowrap; }}
  td {{ padding:10px 12px; border-bottom:1px solid {GRID}; vertical-align:top; }}
  .num {{ font-variant-numeric:tabular-nums; white-space:nowrap; }}
  .thr, .note {{ color:{MUTED}; }}
  .note {{ font-size:12px; margin-top:3px; }}
  .means {{ color:{INK_2}; font-size:12.5px; margin-top:3px; max-width:44ch; }}
  .pill {{ color:#fff; border-radius:999px; padding:2px 9px; font-size:11.5px;
          font-weight:600; white-space:nowrap; }}
  .empty {{ color:{MUTED}; font-style:italic; padding:24px 12px; }}
  .caveat {{ background:#fff8e6; border:1px solid #f0dca8; border-radius:10px;
            padding:13px 16px; font-size:13.5px; color:#5c4813; }}
  @media (prefers-color-scheme: dark) {{
    body {{ background:#0d0d0d; color:#fff; }}
    .card, table, img {{ background:#1a1a19; border-color:rgba(255,255,255,.10); }}
    th, td {{ border-color:#2c2c2a; }}
    .cardlab, .means, .blurb {{ color:#c3c2b7; }}
    .caveat {{ background:#241f10; border-color:#4a3f1c; color:#e8d9a8; }}
  }}
</style>
<main>
<h1>{html.escape(stem)} — print defect report</h1>
<div class="sub">{html.escape(clock.describe())} &nbsp;·&nbsp; {dur:.0f}s of
  recording &nbsp;·&nbsp; object tracked in {valid_pct:.0f}% of analysed frames
  &nbsp;·&nbsp; generated {datetime.now():%Y-%m-%d %H:%M}</div>

<div class="cards">{cards}</div>
<div class="caveat">{html.escape(road_note)}</div>

{"".join(blocks)}

<section><h2>5. Every defect, in order of severity</h2>
<p class="blurb">Peak is the worst value reached during the event, shown against
the threshold it had to beat. Layer is the printed layer the peak fell in.</p>
<div class="scroll"><table>
<tr><th>Severity</th><th>Defect</th><th>Video time</th><th>UTC</th>
    <th>Duration</th><th>Layer</th><th>Peak / threshold</th><th>Road</th></tr>
{_event_rows(events)}
</table></div></section>

<section><h2>6. What was checked, and how</h2>
<p class="blurb">Every defect in the catalogue, whether or not it was found.
&ldquo;absolute&rdquo; thresholds are physical units; &ldquo;relative&rdquo; ones are z-scores
against a local baseline, because there is no universal scale for
&ldquo;too rough&rdquo;. A ⚙ note means the threshold was raised to this recording's
measurement noise floor.</p>
<div class="scroll"><table>
<tr><th>Defect</th><th>Found</th><th>Measurable</th><th>Threshold</th>
    <th>Verdict</th></tr>
{srows}
</table></div></section>
</main>
""")


# ============================================================ driver

def process_video(video_cfg: dict, cfg: dict, imu, gps, want_frames: bool) -> None:
    video_path = Path(video_cfg["path"])
    out_dir = video_output_dir(cfg, video_path)
    stem = video_path.stem
    sig_path = out_dir / "defect_signals.parquet"
    if not sig_path.exists():
        print(f"[13] {stem}: no defect_signals.parquet — run "
              f"'python scripts/defects.py --video {stem}' first")
        return

    print(f"[13] {stem}")
    sig = derive_signals(pd.read_parquet(sig_path),
                         cfg["printer"]["layer_height_mm"])
    thresholds, notes = adaptive_thresholds(sig, cfg)
    events = detect_all(sig, thresholds)

    clock = VideoClock.build(video_cfg, sig, imu)
    if not events.empty:
        events["t_utc"] = clock.to_utc(events["start_t_video_s"]).values
        events["peak_t_utc"] = clock.to_utc(events["peak_t_video_s"]).values
        events = attach_road_context(events, imu, gps)
        events["_rank"] = events["severity"].map(SEVERITY_ORDER)
        events = (events.sort_values(["_rank", "severity_ratio"],
                                     ascending=[True, False])
                  .drop(columns=["_rank"]).reset_index(drop=True))

    summary = build_summary(sig, events, thresholds, notes)

    figs, paths = {}, {}
    builders = [
        ("overview", lambda: fig_overview(sig, events, summary, stem, clock)),
        ("timeline", lambda: fig_timeline(sig, events, clock, stem, imu)),
        ("signals", lambda: fig_signals(sig, events, thresholds, stem)),
    ]
    if want_frames:
        builders.append(
            ("frames", lambda: fig_frames(out_dir, video_path, sig, events, stem)))

    pdf_path = out_dir / "defect_report.pdf"
    with PdfPages(pdf_path) as pdf:
        for key, build in builders:
            fig = build()
            if fig is None:
                continue
            p = out_dir / f"defect_{key}.png"
            fig.savefig(p, dpi=150, facecolor=SURFACE, bbox_inches="tight")
            pdf.savefig(fig, facecolor=SURFACE, bbox_inches="tight")
            plt.close(fig)
            figs[key], paths[key] = p, p

    road_note = ("Road context (IMU / GPS) was available and has been joined to "
                 "every event."
                 if (imu is not None or gps is not None) else
                 "No IMU or GPS log was found, so timestamps rest on "
                 "config.yaml's start_time_utc alone and carry no road context. "
                 "Point sensors.mcap_path / sensors.gpx_path at the logs and "
                 "re-run this stage to correlate defects with vibration.")
    write_html(out_dir / "defect_report.html", stem, events, summary, clock,
               sig, figs, road_note)

    with pd.ExcelWriter(out_dir / "defect_report.xlsx") as xl:
        (events.drop(columns=[c for c in ("peak_t_utc",) if c in events.columns])
         if not events.empty
         else pd.DataFrame({"note": ["no defects detected"]})
         ).to_excel(xl, sheet_name="Events", index=False)
        summary.to_excel(xl, sheet_name="Summary", index=False)
        keep = [c for c in ("frame_idx", "t_video_s", "valid", "height_mm",
                            "height_smooth_mm", "height_achieved_mm", "width_mm",
                            "fill_ratio", "layer_step_mm", "height_drop_mm",
                            "stall_s", "roughness_px", "wobble_px", "stringing",
                            "gap_mm", "layer_idx") if c in sig.columns]
        sig[keep].to_excel(xl, sheet_name="Signals", index=False)

    # ---- console
    n = len(events)
    if n:
        by_sev = events["severity"].value_counts()
        print(f"  {n} defect(s): "
              + ", ".join(f"{by_sev.get(s, 0)} {s}" for s in SEVERITIES))
        for _, e in events.head(8).iterrows():
            utc = f"{e['t_utc']:%H:%M:%S}" if pd.notna(e.get("t_utc")) else "--:--:--"
            print(f"    {SEVERITY_ICON[e['severity']]} {e['severity']:8s} "
                  f"{e['label']:24s} t={e['start_t_video_s']:7.1f}s "
                  f"({utc} UTC) for {e['duration_s']:5.1f}s  "
                  f"peak {e['peak_value']:.2f}/{e['threshold']:.2f} {e['units']}")
        if n > 8:
            print(f"    ... and {n - 8} more — see the report")
    else:
        print("  no defects passed their thresholds")

    weak = summary[summary["coverage_pct"] < MIN_COVERAGE * 100]
    if not weak.empty:
        print("  not judged (too little data): " + ", ".join(weak["name"]))
    for key, note in notes.items():
        print(f"  threshold [{key}]: {note}")
    print(f"  -> open {out_dir / 'defect_report.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None,
                    help="only this video (substring of its path)")
    ap.add_argument("--no-frames", action="store_true",
                    help="skip the evidence-frame figure (avoids touching the video)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    imu, gps = load_sensors(cfg)
    for video_cfg in cfg["videos"]:
        if args.video and args.video not in video_cfg["path"]:
            continue
        process_video(video_cfg, cfg, imu, gps, want_frames=not args.no_frames)


if __name__ == "__main__":
    main()
