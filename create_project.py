from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.project.project_io import (
    default_project_document,
    ensure_project_dirs,
    project_dir_from_name,
    save_project,
    validate_project_name,
)
from src.utils import AppError, configure_utf8_stdio, print_error, print_info, require_file
from src.video_io import VideoReader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a project directory and project.json for one match video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--name", help="Project name, e.g. match_001")
    parser.add_argument("--video", help="Source mp4 video path")
    parser.add_argument("--projects-root", default="projects", help="Parent directory for projects")
    parser.add_argument("--copy-video", action="store_true", help="Copy source video into project/source/")
    parser.add_argument("--video-alias", help="Optional display name for the source video")
    parser.add_argument("--model", default="yolov8n.pt", help="Default YOLO model for this project")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, 0, etc.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    parser.add_argument("--imgsz", type=int, default=1280, help="Default YOLO inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Default person detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="Default YOLO NMS IoU threshold")
    parser.add_argument("--disable-referee-filter", action="store_true", help="Disable referee exclusion filter")
    parser.add_argument("--target-team", default="team_a", choices=["team_a", "team_b"], help="Target player team label")
    parser.add_argument("--disable-team-filter", action="store_true", help="Disable target team candidate filter")
    parser.add_argument("--strict-target-lock", action="store_true", help="Reject candidates outside the anti-warp gate")
    parser.add_argument("--min-target-score", type=float, default=0.45, help="Minimum target candidate score")
    parser.add_argument("--max-pixel-jump", type=float, help="Max pixel jump. Default is about 5%% of video width")
    parser.add_argument("--max-meter-jump", type=float, default=2.0, help="Max meter jump when pitch_config exists")
    return parser


def create_project(args: argparse.Namespace) -> Path:
    if not args.name:
        raise AppError("Project name is required. Example: python create_project.py --name match_001 --video data/input/match.mp4")
    if not args.video:
        raise AppError("Video path is required. Example: python create_project.py --name match_001 --video data/input/match.mp4")

    project_name = validate_project_name(args.name)
    original_video_path = require_file(args.video, "video file").resolve()
    project_dir = project_dir_from_name(project_name, args.projects_root)
    if project_dir.exists():
        raise AppError(f"Project already exists: {project_dir}")

    paths = ensure_project_dirs(project_dir)
    if args.copy_video:
        copied_video_path = paths["source_dir"] / original_video_path.name
        shutil.copy2(original_video_path, copied_video_path)
        video_path = copied_video_path
        video_storage = "copy"
    else:
        video_path = original_video_path
        video_storage = "reference"

    reader = VideoReader(video_path)
    try:
        info = reader.info
    finally:
        reader.release()

    project = default_project_document(
        project_name=project_name,
        project_dir=project_dir,
        video_path=video_path,
        original_video_path=original_video_path,
        video_storage=video_storage,
        fps=info.fps,
        frame_width=info.width,
        frame_height=info.height,
        total_frames=info.frame_count,
        model=args.model,
        device=args.device,
        tracker=args.tracker,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        referee_filter_enabled=not args.disable_referee_filter,
        team_filter_enabled=not args.disable_team_filter,
        target_team=args.target_team,
        strict_target_lock=args.strict_target_lock,
        min_target_score=args.min_target_score,
        max_pixel_jump=args.max_pixel_jump,
        max_meter_jump=args.max_meter_jump,
    )
    duration_sec = float(info.frame_count / info.fps) if info.fps else None
    project["original_video_path"] = str(original_video_path)
    project["video_alias"] = args.video_alias or original_video_path.name
    project["video_resolution"] = f"{info.width}x{info.height}"
    project["duration_sec"] = duration_sec
    project["is_high_resolution_video"] = bool(info.width >= 3840 or info.height >= 2160)
    save_project(project_dir, project)
    return project_dir


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    if not args.name or not args.video:
        print("Usage:")
        print("  python create_project.py --name match_001 --video data/input/match.mp4")
        print("  python create_project.py --name match_001 --video data/input/match.mp4 --copy-video")
        parser.print_help()
        return 0

    try:
        project_dir = create_project(args)
        print_info(f"Project created: {project_dir}")
        print_info(f"project.json: {project_dir / 'project.json'}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("Interrupted by user.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
