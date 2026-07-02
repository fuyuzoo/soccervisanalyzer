from __future__ import annotations

import argparse

from src.datasets.soccernet_adapter import import_soccernet_project
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SoccerNet風データセットをproject形式へ取り込みます。")
    parser.add_argument("--dataset-root", required=True, help="SoccerNet dataset root")
    parser.add_argument("--game-id", required=True, help="game id / game folder name")
    parser.add_argument("--output-project", required=True, help="出力projectフォルダ")
    parser.add_argument("--copy-video", action="store_true", help="動画をproject/sourceへコピーする")
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        project_dir, metadata, events = import_soccernet_project(
            dataset_root=args.dataset_root,
            game_id=args.game_id,
            output_project=args.output_project,
            copy_video=args.copy_video,
        )
        print_info(f"SoccerNet project imported: {project_dir}")
        print_info(f"events: {len(events)}")
        print_info(f"video: {metadata.get('video_path')}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"SoccerNet importに失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
