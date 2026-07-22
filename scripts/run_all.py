"""Run the whole pipeline for a video, in the right order, skipping what is done.

This is the front door. Everything else in scripts/ is a single stage that can
also be run on its own; this just knows the order they go in and which ones are
already up to date.

    python scripts/run_all.py --video 3.54pm            # do whatever is needed
    python scripts/run_all.py --video 3.54pm --status   # show state, run nothing
    python scripts/run_all.py --video 3.54pm --from 10  # redo from stage 10 on
    python scripts/run_all.py --video 3.54pm --only 13  # just one stage
    python scripts/run_all.py --video 3.54pm --force    # redo everything

A stage is "up to date" when all of its outputs exist and none of its inputs is
newer than they are, so a re-run after editing config.yaml or re-segmenting only
repeats the work that actually depends on what changed.

Model training (stages 03 and 04) is NOT part of this. It is a one-off that
produces models/yolo11s-seg-print/weights/best.pt and needs human label
correction in between — see documentation.md §5.
"""

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fe.config import load_config, video_output_dir

SCRIPTS = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Stage:
    num: str
    script: str
    title: str
    outputs: tuple[str, ...]
    inputs: tuple[str, ...] = ()
    needs_video: bool = False        # reads the MP4, so it is slow
    minutes: str = "fast"
    note: str = ""
    extra_args: tuple[str, ...] = field(default_factory=tuple)


# The per-video pipeline, in dependency order.
PIPELINE: tuple[Stage, ...] = (
    Stage("01", "extract_frames", "Index frames, score blur, pick a reference",
          outputs=("frames.parquet", "video_meta.parquet", "reference.jpg"),
          needs_video=True, minutes="~3 min",
          note="also fills label_pool/ for training"),
    Stage("02", "stabilize", "Remove camera shake",
          outputs=("stabilization.parquet", "static_mask.png", "debug_stab.mp4"),
          inputs=("video_meta.parquet",), needs_video=True, minutes="~8 min",
          note="check debug_stab.mp4 afterwards"),
    Stage("05", "run_seg", "Segment bed / nozzle / object / toolhead",
          outputs=("segmentation.parquet",),
          inputs=("stabilization.parquet", "video_meta.parquet"),
          needs_video=True, minutes="~15 min",
          note="the slow one; re-run after any retrain"),
    Stage("07", "nozzle_gap", "Nozzle-to-part gap",
          outputs=("nozzle_gap.parquet", "nozzle_gap.png"),
          inputs=("segmentation.parquet", "frames.parquet"), minutes="~1 min"),
    Stage("08", "layers", "Object height and layer steps",
          outputs=("heights.parquet", "layers.parquet", "layers.png"),
          inputs=("segmentation.parquet", "frames.parquet"), minutes="~1 min",
          note="prints which scale model it used — should say 'pooled'"),
    Stage("09", "reconstruct", "Reconstruct the part layer by layer",
          outputs=("reconstruction.ply", "reconstruction.png",
                   "reconstruction_3d.png", "reconstruction.xlsx"),
          inputs=("segmentation.parquet", "heights.parquet"),
          needs_video=True, minutes="~3 min",
          note="measures width per layer; prints repeatability + overlap"),
    Stage("10", "defects", "Measure per-frame defect signals",
          outputs=("defect_signals.parquet",),
          inputs=("segmentation.parquet", "heights.parquet", "layers.parquet"),
          needs_video=True, minutes="~10 min",
          note="pass --no-video to skip stringing and finish in seconds"),
    Stage("12", "solidify", "Reconstruct an approximate 3D solid",
          outputs=("solid_approx.ply", "solid_approx.png", "heightmap.npy"),
          inputs=("segmentation.parquet",), minutes="~2 min"),
    Stage("11", "timeline", "Fuse everything onto the wall clock (+IMU/GPS)",
          outputs=("timeline.parquet", "timeline.xlsx"),
          inputs=("frames.parquet", "stabilization.parquet", "heights.parquet",
                  "defect_signals.parquet"), minutes="~1 min"),
    Stage("13", "defect_report", "Name the defects and draw the report",
          outputs=("defect_report.html", "defect_report.pdf",
                   "defect_overview.png", "defect_timeline.png"),
          inputs=("defect_signals.parquet",), needs_video=True, minutes="~1 min",
          note="the deliverable — open defect_report.html"),
)

ONE_OFF = (
    ("03", "autolabel", "Bootstrap training labels (Grounding DINO + SAM2)"),
    ("04", "train_seg", "Fine-tune YOLO11s-seg on the corrected dataset"),
    ("06", "calibrate", "Manual bed-corner calibration (optional, needs a GUI)"),
)


def newest(paths) -> float:
    times = [p.stat().st_mtime for p in paths if p.exists()]
    return max(times) if times else 0.0


def oldest(paths) -> float:
    times = [p.stat().st_mtime for p in paths if p.exists()]
    return min(times) if times else 0.0


def stage_state(stage: Stage, out_dir: Path, video: Path) -> tuple[str, str]:
    """('done'|'stale'|'missing', reason)."""
    outs = [out_dir / o for o in stage.outputs]
    missing = [o.name for o in outs if not o.exists()]
    if missing:
        return "missing", f"no {missing[0]}"

    ins = [out_dir / i for i in stage.inputs]
    if stage.num == "01" and video.exists():
        ins.append(video)
    if not ins:
        return "done", ""
    newest_in, oldest_out = newest(ins), oldest(outs)
    if newest_in > oldest_out:
        culprit = max((p for p in ins if p.exists()),
                      key=lambda p: p.stat().st_mtime).name
        return "stale", f"{culprit} is newer"
    return "done", ""


def run_stage(stage: Stage, cfg_path, video_arg: str, extra: list[str]) -> bool:
    cmd = [sys.executable, str(SCRIPTS / f"{stage.script}.py")]
    if cfg_path:
        cmd += ["--config", str(cfg_path)]
    if video_arg:
        cmd += ["--video", video_arg]
    cmd += list(stage.extra_args) + extra
    shown = ["python", f"scripts/{stage.script}.py"] + cmd[2:]
    print(f"\n\033[1m[{stage.num}] {stage.title}\033[0m  ({stage.minutes})")
    print(f"      $ {' '.join(shown)}")
    t0 = time.time()
    result = subprocess.run(cmd)
    dt = time.time() - t0
    if result.returncode != 0:
        print(f"\033[31m      FAILED after {dt:.0f}s (exit {result.returncode})\033[0m")
        return False
    print(f"      done in {dt:.0f}s")
    return True


def print_plan(rows, stem: str) -> None:
    # pad the visible text first, then wrap in colour — padding a string that
    # already contains escape codes counts them and breaks the columns
    mark = {"done": ("✓ up to date", "32"), "stale": ("● stale", "33"),
            "missing": ("● not run", "33"), "skip": ("- skipped", "90")}
    print(f"\n  Pipeline state for \033[1m{stem}\033[0m\n")
    print(f"  {'':4s}{'stage':<20s}{'status':<14s}{'cost':<9s}note")
    print("  " + "-" * 92)
    for stage, state, reason in rows:
        text, color = mark[state]
        status = f"\033[{color}m{text:<14s}\033[0m"
        print(f"  {stage.num:<4s}{stage.script:<20s}{status}"
              f"{stage.minutes:<9s}{reason or stage.note}")
    print()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None,
                    help="substring of the video path; omit to do every video")
    ap.add_argument("--status", action="store_true",
                    help="show what would run, then stop")
    ap.add_argument("--force", action="store_true", help="re-run every stage")
    ap.add_argument("--from", dest="from_stage", default=None,
                    help="start at this stage number, e.g. --from 10")
    ap.add_argument("--only", default=None,
                    help="run only these stage numbers, e.g. --only 10,13")
    ap.add_argument("--fast", action="store_true",
                    help="skip the video decode in stage 10 (no stringing signal)")
    ap.add_argument("--list", action="store_true",
                    help="list every stage in the project and exit")
    args = ap.parse_args()

    if args.list:
        print("\n  Per-video pipeline (run_all.py runs these):\n")
        for s in PIPELINE:
            print(f"  {s.num}  {s.script:<18s}{s.minutes:<9s}{s.title}")
        print("\n  One-off / manual (not run by run_all.py):\n")
        for num, script, title in ONE_OFF:
            print(f"  {num}  {script:<18s}{'':9s}{title}")
        print()
        return

    cfg = load_config(args.config)
    only = {s.strip() for s in args.only.split(",")} if args.only else None

    videos = [v for v in cfg["videos"]
              if not args.video or args.video in v["path"]]
    if not videos:
        sys.exit(f"no configured video matches {args.video!r}")

    for video_cfg in videos:
        video = Path(video_cfg["path"])
        out_dir = video_output_dir(cfg, video)
        stem = video.stem
        if not video.exists():
            print(f"\n  \033[31mvideo file missing: {video}\033[0m")
            continue

        started = args.from_stage is None
        rows, todo = [], []
        # Outputs that this run will rewrite. A stage whose input is in this
        # set must re-run even if it looks current right now, because the file
        # it depends on has not been regenerated *yet* — without this, a
        # downstream stage is judged against a soon-to-be-stale timestamp and
        # silently skipped.
        will_rewrite: set[str] = set()
        for stage in PIPELINE:
            if args.from_stage and stage.num == args.from_stage:
                started = True
            selected = (only is None or stage.num in only) and started
            if not selected:
                rows.append((stage, "skip", ""))
                continue
            state, reason = stage_state(stage, out_dir, video)
            if args.force:
                state, reason = "stale", "forced"
            upstream = will_rewrite.intersection(stage.inputs)
            if state == "done" and upstream:
                state = "stale"
                reason = f"{sorted(upstream)[0]} is being rebuilt"
            rows.append((stage, state, reason))
            if state != "done":
                todo.append(stage)
                will_rewrite.update(stage.outputs)

        print_plan(rows, stem)

        if args.status:
            continue
        if not todo:
            print(f"  Everything is up to date. Open "
                  f"{out_dir / 'defect_report.html'}\n")
            continue

        slow = [s.num for s in todo if s.needs_video]
        print(f"  Will run {len(todo)} stage(s): "
              f"{', '.join(s.num for s in todo)}"
              + (f"   (video decode in {', '.join(slow)})" if slow else ""))

        for stage in todo:
            extra = ["--no-video"] if (args.fast and stage.script == "defects") else []
            if not run_stage(stage, args.config, args.video or stem, extra):
                print(f"\n  Stopped at stage {stage.num}. Fix the error above and "
                      f"re-run:  python scripts/run_all.py --video {stem} "
                      f"--from {stage.num}\n")
                sys.exit(1)

        print(f"\n  \033[32mDone.\033[0m Open {out_dir / 'defect_report.html'}\n")


if __name__ == "__main__":
    main()
