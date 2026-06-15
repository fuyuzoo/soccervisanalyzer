from __future__ import annotations

import argparse

from src.pitch_calibration import create_calibration, parse_world_points
from src.project_io import (
    get_project_paths,
    load_project,
    path_for_project_json,
    resolve_project_path,
    save_project,
)
from src.utils import AppError, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="動画フレーム上のコート基準点からホモグラフィを作成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", help="入力mp4動画")
    parser.add_argument("--project", help="projects/<name>/project.json を使う。例: --project match_001")
    parser.add_argument("--frame", type=int, default=0, help="キャリブレーションに使うフレーム")
    parser.add_argument("--output", default="config/pitch_config.json", help="保存先JSON")
    parser.add_argument("--pitch-width-m", type=float, default=105.0, help="ピッチX方向の実寸m。通常フルコートは105")
    parser.add_argument("--pitch-height-m", type=float, default=68.0, help="ピッチY方向の実寸m。通常フルコートは68")
    parser.add_argument(
        "--world-points",
        help='クリック点に対応する実座標。例: "0,0;105,0;105,68;0,68"。未指定なら4隅。',
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.video and not args.project:
        print("使い方例:")
        print("  python calibrate_pitch.py --video data/input/match.mp4 --frame 0")
        print("  python calibrate_pitch.py --project match_001 --frame 0")
        print("\n4隅を、左上→右上→右下→左下の順にクリックします。")
        parser.print_help()
        return 0

    try:
        project = None
        project_dir = None
        project_paths = None
        if args.project:
            project, project_dir = load_project(args.project)
            project_paths = get_project_paths(project_dir)
            project_video_path = resolve_project_path(project_dir, project.get("video_path"))
            if project_video_path is None:
                raise AppError("project.json に video_path がありません。create_project.py で作り直してください。")
            args.video = str(project_video_path)
            args.output = str(project_paths["pitch_config_json"])

        world_points = parse_world_points(args.world_points)
        calibration = create_calibration(
            video_path=args.video,
            output_path=args.output,
            frame_index=args.frame,
            pitch_width_m=args.pitch_width_m,
            pitch_height_m=args.pitch_height_m,
            world_points=world_points,
        )
        if project is not None and project_dir is not None and project_paths is not None:
            project["pitch"] = project.get("pitch", {})
            project["pitch"].update(
                {
                    "config_path": path_for_project_json(project_dir, project_paths["pitch_config_json"]),
                    "pitch_width_m": calibration.pitch_width_m,
                    "pitch_height_m": calibration.pitch_height_m,
                    "calibration_frame_index": calibration.calibration_frame_index,
                    "image_points": calibration.image_points,
                    "world_points": calibration.world_points,
                }
            )
            project["cache_paths"] = project.get("cache_paths", {})
            project["cache_paths"]["pitch_config_json"] = path_for_project_json(project_dir, project_paths["pitch_config_json"])
            save_project(project_dir, project)

        print_info(f"キャリブレーションを保存しました: {args.output}")
        print_info(f"image_points: {calibration.image_points}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("ユーザー操作により中断しました。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
