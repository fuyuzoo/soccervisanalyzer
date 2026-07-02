from __future__ import annotations

import argparse
from pathlib import Path

from src.pitch_calibration import PITCH_POINT_LABELS, create_calibration, parse_point_labels, parse_world_points
from src.project.project_io import (
    ensure_project_dirs,
    get_project_paths,
    load_project,
    path_for_project_json,
    resolve_project_path,
    save_project,
    update_project_run,
)
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="動画フレーム上のコート基準点からホモグラフィを作成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", help="入力mp4動画")
    parser.add_argument("--project", help="projects/<name>/project.json を使う。例: --project match_001")
    parser.add_argument("--run-name", help="project/runs/<run-name>/ にpitch_configと確認画像を保存する")
    parser.add_argument("--frame", type=int, default=0, help="キャリブレーションに使うフレーム")
    parser.add_argument("--output", default="config/pitch_config.json", help="保存先JSON")
    parser.add_argument("--pitch-width-m", type=float, default=105.0, help="ピッチX方向の実寸m。通常フルコートは105")
    parser.add_argument("--pitch-height-m", type=float, default=68.0, help="ピッチY方向の実寸m。通常フルコートは68")
    parser.add_argument(
        "--preset-points",
        help="クリックするピッチ基準点ラベルをカンマ区切りで指定。未指定なら従来の4隅方式。",
    )
    parser.add_argument(
        "--world-points",
        help='クリック点に対応する実座標。例: "0,0;105,0;105,68;0,68"。未指定なら4隅。',
    )
    parser.add_argument("--list-points", action="store_true", help="利用可能なピッチ基準点ラベルを表示して終了")
    parser.add_argument("--no-ransac", action="store_true", help="複数点でもRANSACを使わずホモグラフィを推定")
    parser.add_argument("--ransac-threshold-px", type=float, default=5.0, help="RANSACの再投影しきい値px")
    parser.add_argument(
        "--coordinate-direction",
        default="x_left_goal_to_right_goal_y_top_to_bottom",
        help="ピッチ座標系の説明",
    )
    parser.add_argument(
        "--pitch-orientation",
        default="left_goal_x0_right_goal_xmax",
        help="ピッチ向きの説明",
    )
    parser.add_argument("--left-goal-label", default="left_goal", help="左ゴール側の表示名")
    parser.add_argument("--right-goal-label", default="right_goal", help="右ゴール側の表示名")
    parser.add_argument("--overlay-output", help="pitch_calibration_overlay.png の保存先")
    parser.add_argument("--warp-output", help="pitch_warp_preview.png の保存先")
    return parser


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    if args.list_points:
        print("利用可能なピッチ基準点ラベル:")
        for label in PITCH_POINT_LABELS:
            print(f"  - {label}")
        return 0
    if not args.video and not args.project:
        print("使い方例:")
        print("  python calibrate_pitch.py --video data/input/match.mp4 --frame 0")
        print("  python calibrate_pitch.py --project match_001 --frame 0")
        print("\n4隅方式は簡易版です。精度を上げる場合は --preset-points で8点以上を指定してください。")
        parser.print_help()
        return 0

    try:
        project = None
        project_dir = None
        project_paths = None
        if args.project:
            project, project_dir = load_project(args.project)
            project_paths = ensure_project_dirs(project_dir, run_name=args.run_name) if args.run_name else get_project_paths(project_dir)
            project_video_path = resolve_project_path(project_dir, project.get("video_path"))
            if project_video_path is None:
                raise AppError("project.json に video_path がありません。create_project.py で作り直してください。")
            args.video = str(project_video_path)
            args.output = str(project_paths["pitch_config_json"])
            args.overlay_output = args.overlay_output or str(project_paths["pitch_calibration_overlay_png"])
            args.warp_output = args.warp_output or str(project_paths["pitch_warp_preview_png"])

        world_points = parse_world_points(args.world_points)
        point_labels = parse_point_labels(args.preset_points)
        if not args.overlay_output:
            args.overlay_output = str(Path(args.output).parent / "pitch_calibration_overlay.png")
        if not args.warp_output:
            args.warp_output = str(Path(args.output).parent / "pitch_warp_preview.png")
        calibration = create_calibration(
            video_path=args.video,
            output_path=args.output,
            frame_index=args.frame,
            pitch_width_m=args.pitch_width_m,
            pitch_height_m=args.pitch_height_m,
            world_points=world_points,
            point_labels=point_labels,
            use_ransac=not args.no_ransac,
            ransac_threshold_px=args.ransac_threshold_px,
            coordinate_direction=args.coordinate_direction,
            pitch_orientation=args.pitch_orientation,
            left_goal_label=args.left_goal_label,
            right_goal_label=args.right_goal_label,
            overlay_path=args.overlay_output,
            warp_preview_path=args.warp_output,
        )
        if project is not None and project_dir is not None and project_paths is not None:
            pitch_data = {
                "config_path": path_for_project_json(project_dir, project_paths["pitch_config_json"]),
                "pitch_width_m": calibration.pitch_width_m,
                "pitch_height_m": calibration.pitch_height_m,
                "coordinate_direction": calibration.coordinate_direction,
                "pitch_orientation": calibration.pitch_orientation,
                "left_goal_label": calibration.left_goal_label,
                "right_goal_label": calibration.right_goal_label,
                "calibration_frame_index": calibration.calibration_frame_index,
                "image_points": calibration.image_points,
                "world_points": calibration.world_points,
                "point_labels": calibration.point_labels,
                "reprojection_error_mean": calibration.reprojection_error_mean,
                "reprojection_error_max": calibration.reprojection_error_max,
                "calibration_quality": calibration.calibration_quality,
                "used_ransac": calibration.used_ransac,
                "inlier_count": calibration.inlier_count,
                "outlier_count": calibration.outlier_count,
                "overlay_path": path_for_project_json(project_dir, project_paths["pitch_calibration_overlay_png"]),
                "warp_preview_path": path_for_project_json(project_dir, project_paths["pitch_warp_preview_png"]),
            }
            cache_paths = {"pitch_config_json": path_for_project_json(project_dir, project_paths["pitch_config_json"])}
            output_paths = {
                "pitch_calibration_overlay_png": path_for_project_json(project_dir, project_paths["pitch_calibration_overlay_png"]),
                "pitch_warp_preview_png": path_for_project_json(project_dir, project_paths["pitch_warp_preview_png"]),
            }
            if args.run_name:
                update_project_run(
                    project,
                    args.run_name,
                    {
                        "run_dir": path_for_project_json(project_dir, project_paths["run_dir"]),
                        "pitch": pitch_data,
                        "cache_paths": cache_paths,
                        "output_paths": output_paths,
                    },
                )
            else:
                project["pitch"] = project.get("pitch", {})
                project["pitch"].update(pitch_data)
                project["pitch_width_m"] = calibration.pitch_width_m
                project["pitch_height_m"] = calibration.pitch_height_m
                project["coordinate_direction"] = calibration.coordinate_direction
                project["pitch_orientation"] = calibration.pitch_orientation
                project["left_goal_label"] = calibration.left_goal_label
                project["right_goal_label"] = calibration.right_goal_label
                project["cache_paths"] = project.get("cache_paths", {})
                project["cache_paths"].update(cache_paths)
                project["output_paths"] = project.get("output_paths", {})
                project["output_paths"].update(output_paths)
            save_project(project_dir, project)

        print_info(f"キャリブレーションを保存しました: {args.output}")
        print_info(f"image_points: {calibration.image_points}")
        print_info(
            f"quality={calibration.calibration_quality}, "
            f"mean_error={calibration.reprojection_error_mean:.2f}px, "
            f"max_error={calibration.reprojection_error_max:.2f}px"
        )
        print_info(f"確認画像: {args.overlay_output}")
        print_info(f"ワープ確認画像: {args.warp_output}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("ユーザー操作により中断しました。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
