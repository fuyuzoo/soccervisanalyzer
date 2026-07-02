from __future__ import annotations

import argparse
from pathlib import Path

from src.datasets.soccernet_adapter import create_project_from_video, load_annotation_events
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="任意の試合動画データをproject形式へ取り込みます。")
    parser.add_argument("--video", required=True, help="動画ファイル")
    parser.add_argument("--annotations", help="任意のannotation JSON")
    parser.add_argument("--name", required=True, help="project名または出力projectパス")
    parser.add_argument("--fps", type=float, help="annotationのframe変換に使うfps。未指定なら動画fpsを使用")
    parser.add_argument("--projects-root", default="projects")
    parser.add_argument("--copy-video", action="store_true")
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    output_project = Path(args.name)
    if not output_project.parts or len(output_project.parts) == 1:
        output_project = Path(args.projects_root) / args.name
    try:
        events, annotation_metadata = load_annotation_events(args.annotations, fps=args.fps)
        metadata = {
            "dataset_type": "generic_match",
            "video_path": str(Path(args.video).resolve()),
            "annotation_path": str(Path(args.annotations).resolve()) if args.annotations else None,
            "event_count": int(len(events)),
            "annotation_metadata": annotation_metadata,
        }
        project_dir = create_project_from_video(
            output_project=output_project,
            video_path=args.video,
            original_video_path=args.video,
            copy_video=args.copy_video,
            metadata=metadata,
            events=events,
        )
        print_info(f"dataset project imported: {project_dir}")
        print_info(f"events: {len(events)}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"dataset importに失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
