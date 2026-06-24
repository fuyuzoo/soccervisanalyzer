from __future__ import annotations

import argparse
from pathlib import Path

from src.analytics import analyze_track
from src.analytics.activity import activity_report
from src.analytics.pitch_zones import zone_statistics
from src.analytics.position_estimation import estimate_position
from src.analytics.sprint_detection import detect_sprints
from src.project.project_io import (
    ensure_project_dirs,
    get_project_paths,
    load_project,
    path_for_project_json,
    resolve_project_path,
    save_project,
    update_project_run,
    utc_now_iso,
)
from src.utils import AppError, configure_utf8_stdio, ensure_dir, load_json, print_error, print_info, save_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="追跡CSVをピッチ座標に変換し、距離・速度・サッカー分析を出力します。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", help="projects/<name>/project.json を使う例: --project match_001")
    parser.add_argument("--run-name", help="project/runs/<run-name>/ のtracksを優先し、結果もrun配下へ保存")
    parser.add_argument("--csv", default="data/output/track.csv", help="run_tracker.py が出力した追跡CSV")
    parser.add_argument("--pitch-config", default="config/pitch_config.json", help="calibrate_pitch.py が出力したJSON")
    parser.add_argument("--output-dir", default="data/output", help="分析結果の出力フォルダ")
    parser.add_argument("--output-csv", help="分析済みCSV。未指定なら output-dir/track_analyzed.csv")
    parser.add_argument("--smoothing-window", type=int, default=5, help="速度推定の平滑化フレーム幅")
    parser.add_argument("--max-speed-km-h", type=float, default=40.0, help="この値以上の速度を外れ値として補正するしきい値")
    parser.add_argument("--sprint-speed-km-h", type=float, default=25.0, help="スプリント判定速度しきい値")
    parser.add_argument("--sprint-min-duration-sec", type=float, default=1.0, help="スプリントとして数える最低継続秒数")
    return parser


def _first_fps_value(df) -> float | None:
    if "fps" not in df.columns or df.empty:
        return None
    try:
        value = float(df["fps"].dropna().iloc[0])
        return value if value > 0 else None
    except Exception:
        return None


def _attack_direction_from_pitch_config(pitch_config: dict) -> str:
    value = (
        pitch_config.get("attack_direction")
        or pitch_config.get("coordinate_direction")
        or pitch_config.get("pitch_orientation")
        or "left_to_right"
    )
    value = str(value).lower()
    return value if value in {"left_to_right", "right_to_left"} else "left_to_right"


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    if not args.csv and not args.project:
        parser.print_help()
        return 0

    try:
        project = None
        project_dir = None
        project_paths = None
        if args.project:
            project, project_dir = load_project(args.project)
            project_paths = ensure_project_dirs(project_dir, run_name=args.run_name) if args.run_name else get_project_paths(project_dir)
            root_paths = get_project_paths(project_dir)
            candidates = [
                project_paths["tracks_corrected_csv"],
                project_paths["tracks_interpolated_csv"],
                project_paths["tracks_raw_csv"],
                root_paths["tracks_corrected_csv"],
                root_paths["tracks_interpolated_csv"],
                root_paths["tracks_raw_csv"],
            ]
            args.csv = str(next((path for path in candidates if path.exists()), project_paths["tracks_raw_csv"]))

            pitch_config_value = (
                project.get("pitch", {}).get("config_path")
                or project.get("cache_paths", {}).get("pitch_config_json")
                or str(root_paths["pitch_config_json"])
            )
            run_pitch_config = project_paths["pitch_config_json"] if project_paths["pitch_config_json"].exists() else None
            pitch_config_path = run_pitch_config or resolve_project_path(project_dir, pitch_config_value)
            if pitch_config_path is None:
                raise AppError("project.json に pitch_config.json のパスがありません。calibrate_pitch.py を実行してください。")
            args.pitch_config = str(pitch_config_path)
            args.output_dir = str(project_paths["outputs_dir"])
            if not args.output_csv:
                args.output_csv = str(project_paths["track_analyzed_csv"])

        output_dir = Path(args.output_dir)
        ensure_dir(output_dir)
        output_csv = Path(args.output_csv) if args.output_csv else output_dir / "track_analyzed.csv"

        df, summary = analyze_track(
            track_csv=args.csv,
            pitch_config_json=args.pitch_config,
            output_csv=output_csv,
            smoothing_window=args.smoothing_window,
            max_speed_km_h=args.max_speed_km_h,
        )

        try:
            from src.visualization import (
                save_heatmap,
                save_movement_heatmap,
                save_occupancy_heatmap,
                save_pitch_trajectory,
                save_speed_graph,
            )
        except ModuleNotFoundError as exc:
            raise AppError(
                "グラフ描画ライブラリを読み込めませんでした。\n"
                "仮想環境を有効化し、pip install -r requirements.txt を実行してください。"
            ) from exc

        pitch_config = load_json(args.pitch_config)
        pitch_width_m = float(pitch_config["pitch_width_m"])
        pitch_height_m = float(pitch_config["pitch_height_m"])
        attack_direction = _attack_direction_from_pitch_config(pitch_config)
        fps = _first_fps_value(df)

        df, sprint_summary = detect_sprints(
            df,
            speed_threshold_km_h=args.sprint_speed_km_h,
            min_duration_sec=args.sprint_min_duration_sec,
            fps=fps,
        )
        df, zone_summary = zone_statistics(
            df,
            pitch_width_m,
            pitch_height_m,
            attack_direction=attack_direction,
            fps=fps,
        )
        position_summary = estimate_position(df, pitch_width_m, pitch_height_m, attack_direction=attack_direction)
        activity_summary = activity_report(df, fps=fps)
        df.to_csv(output_csv, index=False, encoding="utf-8-sig")

        save_pitch_trajectory(df, output_dir / "pitch_trajectory.png", pitch_width_m, pitch_height_m)
        save_heatmap(df, output_dir / "heatmap.png", pitch_width_m, pitch_height_m)
        save_occupancy_heatmap(df, output_dir / "heatmap_occupancy.png", pitch_width_m, pitch_height_m)
        save_movement_heatmap(df, output_dir / "heatmap_movement.png", pitch_width_m, pitch_height_m)
        save_speed_graph(df, output_dir / "speed_graph.png")

        save_json(output_dir / "zone_statistics.json", zone_summary)
        save_json(output_dir / "position_estimation.json", position_summary)
        save_json(output_dir / "sprint_report.json", sprint_summary)
        save_json(output_dir / "activity_report.json", activity_summary)

        summary.update(
            {
                "estimated_position": position_summary.get("estimated_position"),
                "position_confidence": position_summary.get("confidence"),
                "sprint_count": sprint_summary.get("sprint_count"),
                "total_sprint_duration_sec": sprint_summary.get("total_sprint_duration_sec"),
                "high_intensity_distance_m": activity_summary.get("high_intensity_distance_m"),
                "low_intensity_distance_m": activity_summary.get("low_intensity_distance_m"),
                "stopped_time_sec": activity_summary.get("stopped_time_sec"),
                "most_occupied_zone": zone_summary.get("most_occupied_zone"),
                "zone_transition_count": zone_summary.get("zone_transition_count"),
            }
        )
        summary_path = output_dir / "summary.json"
        save_json(summary_path, summary)

        lost_df = df[df["lost_flag"].astype(bool)]
        lost_df.to_csv(output_dir / "lost_frames.csv", index=False, encoding="utf-8-sig")

        if project is not None and project_dir is not None and project_paths is not None:
            output_paths = {
                "track_analyzed_csv": path_for_project_json(project_dir, output_csv),
                "pitch_trajectory_png": path_for_project_json(project_dir, output_dir / "pitch_trajectory.png"),
                "heatmap_png": path_for_project_json(project_dir, output_dir / "heatmap.png"),
                "heatmap_occupancy_png": path_for_project_json(project_dir, output_dir / "heatmap_occupancy.png"),
                "heatmap_movement_png": path_for_project_json(project_dir, output_dir / "heatmap_movement.png"),
                "speed_graph_png": path_for_project_json(project_dir, output_dir / "speed_graph.png"),
                "summary_json": path_for_project_json(project_dir, summary_path),
                "zone_statistics_json": path_for_project_json(project_dir, output_dir / "zone_statistics.json"),
                "position_estimation_json": path_for_project_json(project_dir, output_dir / "position_estimation.json"),
                "sprint_report_json": path_for_project_json(project_dir, output_dir / "sprint_report.json"),
                "activity_report_json": path_for_project_json(project_dir, output_dir / "activity_report.json"),
            }
            analysis = {
                "updated_at": utc_now_iso(),
                "run_name": args.run_name,
                "source_track_csv": path_for_project_json(project_dir, args.csv),
                "pitch_config_path": path_for_project_json(project_dir, args.pitch_config),
                "output_csv": path_for_project_json(project_dir, output_csv),
                "smoothing_window": args.smoothing_window,
                "max_speed_km_h": args.max_speed_km_h,
                "sprint_speed_km_h": args.sprint_speed_km_h,
                "sprint_min_duration_sec": args.sprint_min_duration_sec,
                "attack_direction": attack_direction,
            }
            if args.run_name:
                update_project_run(
                    project,
                    args.run_name,
                    {
                        "run_dir": path_for_project_json(project_dir, project_paths["run_dir"]),
                        "output_paths": output_paths,
                        "analysis": analysis,
                        "summary": summary,
                    },
                )
            else:
                project["output_paths"] = project.get("output_paths", {})
                project["output_paths"].update(output_paths)
                project["analysis"] = analysis
                project["summary"] = summary
            save_project(project_dir, project)

        print_info(f"分析済みCSV: {output_csv}")
        print_info(f"軌跡: {output_dir / 'pitch_trajectory.png'}")
        print_info(f"ヒートマップ: {output_dir / 'heatmap.png'}")
        print_info(f"滞在ヒートマップ: {output_dir / 'heatmap_occupancy.png'}")
        print_info(f"移動ヒートマップ: {output_dir / 'heatmap_movement.png'}")
        print_info(f"速度グラフ: {output_dir / 'speed_graph.png'}")
        print_info(f"summary: {output_dir / 'summary.json'}")
        print_info(f"zone statistics: {output_dir / 'zone_statistics.json'}")
        print_info(f"position estimation: {output_dir / 'position_estimation.json'}")
        print_info(f"sprint report: {output_dir / 'sprint_report.json'}")
        print_info(f"activity report: {output_dir / 'activity_report.json'}")
        print_info(f"lost抽出CSV: {output_dir / 'lost_frames.csv'}")
        print_info(f"総移動距離: {summary['total_distance_m']:.1f} m")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("ユーザー操作により中断しました。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
