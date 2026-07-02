from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from video_probe import probe_video
from src.project.project_io import ensure_project_dirs, load_project, resolve_project_path, save_project, update_project_run, utc_now_iso
from src.utils import AppError, configure_utf8_stdio, load_json, print_error, print_info, save_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a safe short 8K validation workflow.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> or project.json")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--run-name", default="quick_test_300")
    parser.add_argument("--preset", default="quick_test_300")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-tracking", action="store_true", help="Only generate checklist/report from existing outputs")
    return parser


def run_step(command: list[str], cwd: Path) -> dict[str, Any]:
    started = time.perf_counter()
    print_info("Running: " + " ".join(command))
    proc = subprocess.run(command, cwd=str(cwd), text=True, encoding="utf-8", errors="replace")
    elapsed = time.perf_counter() - started
    return {"command": command, "exit_code": proc.returncode, "elapsed_sec": elapsed}


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return load_json(path)
    except Exception:
        return {}


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# 8K Test Pipeline Report",
        "",
        f"- Project: {report.get('project')}",
        f"- Run: {report.get('run_name')}",
        f"- Preset: {report.get('preset')}",
        f"- Created: {report.get('created_at')}",
        "",
        "## Video",
    ]
    video = report.get("video_probe", {}) or {}
    for key in ["video_path", "resolution", "fps", "frame_count", "duration_sec", "codec", "estimated_file_size_gb"]:
        lines.append(f"- {key}: {video.get(key)}")
    if video.get("warnings"):
        lines += ["", "## Warnings"] + [f"- {w}" for w in video.get("warnings", [])]
    lines += ["", "## Steps"]
    for step in report.get("steps", []):
        lines.append(f"- {step.get('name')}: exit_code={step.get('exit_code')} elapsed={step.get('elapsed_sec'):.1f}s")
    tracking = report.get("tracking", {}) or {}
    validation = report.get("validation", {}) or {}
    lines += [
        "",
        "## Summary",
        f"- tracking_success_rate: {tracking.get('tracking_success_rate')}",
        f"- lost_frame_count: {tracking.get('lost_frame_count')}",
        f"- processed_frames: {tracking.get('processed_frames') or tracking.get('total_processed_frames')}",
        f"- validation_status: {validation.get('overall_status') or validation.get('status')}",
        "",
        "## Recommended next steps",
    ]
    lines += [f"- {item}" for item in report.get("recommendations", [])]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        project, project_dir = load_project(args.project)
        paths = ensure_project_dirs(project_dir, run_name=args.run_name)
        root_paths = ensure_project_dirs(project_dir)
        video_path = resolve_project_path(project_dir, project.get("video_path"))
        if video_path is None:
            raise AppError("project.json has no video_path.")
        video_report = probe_video(video_path)
        steps: list[dict[str, Any]] = []
        recommendations: list[str] = []
        pitch_path = root_paths["pitch_config_json"]
        if not pitch_path.exists():
            recommendations.append("Run calibration before trusting distance/speed analysis.")
        target_profile = paths["target_profile_json"]
        if not target_profile.exists():
            recommendations.append("The first tracking step may require manual ROI selection because target_profile.json is missing.")
        if not args.skip_tracking:
            cmd = [
                sys.executable,
                "run_tracker.py",
                "--project", str(project_dir),
                "--run-name", args.run_name,
                "--preset", args.preset,
                "--device", args.device,
                "--start-frame", str(args.start_frame),
                "--no-preview",
            ]
            step = run_step(cmd, Path.cwd())
            step["name"] = "run_tracker"
            steps.append(step)
            if step["exit_code"] != 0:
                recommendations.append("run_tracker failed. Check ROI selection, CUDA/PyTorch, and initial_detection_debug outputs.")
        if paths["tracks_raw_csv"].exists():
            for name, cmd in [
                ("analyze_track", [sys.executable, "analyze_track.py", "--project", str(project_dir), "--run-name", args.run_name]),
                ("validate_analysis", [sys.executable, "validate_analysis.py", "--project", str(project_dir), "--run-name", args.run_name]),
            ]:
                step = run_step(cmd, Path.cwd())
                step["name"] = name
                steps.append(step)
        else:
            recommendations.append("tracks_raw.csv is missing. Run tracking first.")
        tracking = read_json(paths["track_log_json"])
        validation = read_json(paths["validation_report_json"])
        report = {
            "project": str(project_dir),
            "run_name": args.run_name,
            "preset": args.preset,
            "created_at": utc_now_iso(),
            "video_probe": video_report,
            "steps": steps,
            "tracking": tracking,
            "validation": validation,
            "recommendations": recommendations,
        }
        out_json = paths["outputs_dir"] / "8k_test_pipeline_report.json"
        out_md = paths["outputs_dir"] / "8k_test_pipeline_report.md"
        save_json(out_json, report)
        write_markdown(out_md, report)
        update_project_run(project, args.run_name, {"eight_k_pipeline": {"report_json": str(out_json), "report_md": str(out_md), "summary": {"tracking_success_rate": tracking.get("tracking_success_rate"), "lost_frame_count": tracking.get("lost_frame_count")}}})
        save_project(project_dir, project)
        print_info(f"Saved: {out_json}")
        print_info(f"Saved: {out_md}")
        return 0 if all(step.get("exit_code") == 0 for step in steps) else 1
    except AppError as exc:
        print_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
