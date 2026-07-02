from __future__ import annotations

import argparse

from src.match_analysis.player_tracks import standardize_player_tracks
from src.project.project_io import ensure_project_dirs, load_project, path_for_project_json, save_project, update_project_run, utc_now_iso
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="all_tracks.csvを研究用の全選手トラック形式へ標準化します。")
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="run名")
    return parser


def run(args: argparse.Namespace) -> dict:
    project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    if not paths["all_tracks_csv"].exists():
        raise AppError(f"all_tracks.csv が見つかりません。先に run_tracker.py を実行してください: {paths['all_tracks_csv']}")

    root_pitch_config = project_dir / "cache" / "pitch_config.json"
    pitch_config_json = paths["pitch_config_json"] if paths["pitch_config_json"].exists() else root_pitch_config
    standardized, quality, report = standardize_player_tracks(
        all_tracks_csv=paths["all_tracks_csv"],
        tracks_raw_csv=paths["tracks_raw_csv"],
        target_profile_json=paths["target_profile_json"],
        pitch_config_json=pitch_config_json,
        output_csv=paths["players_tracks_standardized_csv"],
        report_json=paths["players_tracks_report_json"],
        quality_csv=paths["player_track_quality_csv"],
        quality_report_json=paths["player_track_quality_report_json"],
        quality_png=paths["player_track_quality_png"],
        all_players_trajectory_png=paths["all_players_trajectory_png"],
        team_trajectories_png=paths["team_trajectories_png"],
        player_presence_timeline_png=paths["player_presence_timeline_png"],
        source_run=args.run_name,
    )

    data = {
        "player_tracks": {
            "updated_at": utc_now_iso(),
            "standardized_csv": path_for_project_json(project_dir, paths["players_tracks_standardized_csv"]),
            "report_json": path_for_project_json(project_dir, paths["players_tracks_report_json"]),
            "track_quality_csv": path_for_project_json(project_dir, paths["player_track_quality_csv"]),
            "track_quality_report_json": path_for_project_json(project_dir, paths["player_track_quality_report_json"]),
            "summary": {
                "row_count": report.get("row_count"),
                "track_count": report.get("track_count"),
                "pitch_coordinate_coverage": report.get("pitch_coordinate_coverage"),
                "team_unknown_rate": report.get("team_unknown_rate"),
                "bad_track_count": report.get("track_quality", {}).get("bad_track_count"),
            },
        }
    }
    if args.run_name:
        update_project_run(project, args.run_name, data)
    else:
        project.update(data)
    save_project(project_dir, project)
    report["quality_rows"] = int(len(quality))
    report["standardized_rows"] = int(len(standardized))
    return report


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(
            "standardized player tracks: "
            f"rows={report.get('row_count')} tracks={report.get('track_count')} "
            f"pitch_coverage={report.get('pitch_coordinate_coverage')}"
        )
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"全選手トラック標準化に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
