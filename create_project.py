from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.project_io import (
    default_project_document,
    ensure_project_dirs,
    project_dir_from_name,
    save_project,
    validate_project_name,
)
from src.utils import AppError, print_error, print_info, require_file
from src.video_io import VideoReader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="1試合分のプロジェクトフォルダとproject.jsonを作成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--name", help="プロジェクト名。例: match_001")
    parser.add_argument("--video", help="元動画mp4のパス")
    parser.add_argument("--projects-root", default="projects", help="プロジェクトを作成する親フォルダ")
    parser.add_argument("--copy-video", action="store_true", help="元動画を project/source/ にコピーする")
    parser.add_argument("--model", default="yolov8n.pt", help="このプロジェクトで使うYOLOモデル")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda など")
    return parser


def create_project(args: argparse.Namespace) -> Path:
    if not args.name:
        raise AppError("プロジェクト名が指定されていません。例: python create_project.py --name match_001 --video data/input/match.mp4")
    if not args.video:
        raise AppError("動画ファイルが指定されていません。例: python create_project.py --name match_001 --video data/input/match.mp4")

    project_name = validate_project_name(args.name)
    original_video_path = require_file(args.video, "動画ファイル").resolve()
    project_dir = project_dir_from_name(project_name, args.projects_root)
    if project_dir.exists():
        raise AppError(f"プロジェクトは既に存在します: {project_dir}")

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
    )
    save_project(project_dir, project)
    return project_dir


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.name or not args.video:
        print("使い方例:")
        print("  python create_project.py --name match_001 --video data/input/match.mp4")
        print("  python create_project.py --name match_001 --video data/input/match.mp4 --copy-video")
        print("\n参照パス方式がデフォルトです。--copy-video を付けると source/ に動画をコピーします。")
        parser.print_help()
        return 0

    try:
        project_dir = create_project(args)
        print_info(f"プロジェクトを作成しました: {project_dir}")
        print_info(f"project.json: {project_dir / 'project.json'}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("ユーザー操作により中断しました。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
