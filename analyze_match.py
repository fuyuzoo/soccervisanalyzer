from __future__ import annotations

import argparse
from typing import Any

from src.match_analysis.ball_detection import prepare_ball_tracks
from src.match_analysis.common import load_json_safe, write_json
from src.match_analysis.offside_line import estimate_offside_line
from src.match_analysis.pass_detection import detect_passes
from src.match_analysis.possession import estimate_possession
from src.match_analysis.pressing import calculate_pressing
from src.match_analysis.team_shape import analyze_team_shape
from src.project.project_io import ensure_project_dirs, load_project, path_for_project_json, resolve_project_path, save_project, update_project_run, utc_now_iso
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="試合全体解析AI Research MVPを実行します。")
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="run名")
    parser.add_argument("--ball-model", default="yolov8n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ball-conf", type=float, default=0.05)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-possession-distance-m", type=float, default=10.0, help="pitch座標で保持者候補とみなす最大距離[m]")
    return parser


def write_markdown(path, report: dict[str, Any]) -> None:
    lines = [
        "# Match Analysis Report",
        "",
        f"- created_at: {report.get('created_at')}",
        f"- project: {report.get('project_name')}",
        f"- run_name: {report.get('run_name') or '-'}",
        "",
        "## Ball Detection",
    ]
    for key, value in report.get("ball_detection", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Ball Interpolation"])
    for key, value in report.get("ball_interpolation", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Possession"])
    for key, value in report.get("possession", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Pass Detection"])
    for key, value in report.get("passes", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Team Shape"])
    for key, value in report.get("team_shape", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Pressing"])
    for key, value in report.get("pressing", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Offside Line Candidates"])
    for key, value in report.get("offside_line", {}).items():
        lines.append(f"- {key}: {value}")
    if report.get("player_tracks"):
        lines.extend(["", "## Standardized Player Tracks"])
        for key, value in report.get("player_tracks", {}).items():
            lines.append(f"- {key}: {value}")
    if report.get("soccernet_metadata"):
        lines.extend(["", "## SoccerNet / Dataset Metadata"])
        for key, value in report.get("soccernet_metadata", {}).items():
            lines.append(f"- {key}: {value}")
    if report.get("event_alignment"):
        lines.extend(["", "## Event Alignment"])
        for key, value in report.get("event_alignment", {}).items():
            lines.append(f"- {key}: {value}")
    if report.get("evaluations"):
        lines.extend(["", "## Evaluation Summary"])
        for key, value in report.get("evaluations", {}).items():
            lines.append(f"- {key}: {value}")
    lines.extend(["", "## Notes"])
    lines.append("- 研究用MVPです。公式判定や戦術評価として断定せず、可視化候補として検証してください。")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    video_path = resolve_project_path(project_dir, project.get("video_path"))
    root_pitch_config = project_dir / "cache" / "pitch_config.json"
    pitch_config_path = paths["pitch_config_json"] if paths["pitch_config_json"].exists() else root_pitch_config
    pitch_config = load_json_safe(pitch_config_path)
    players_tracks_csv = paths["players_tracks_standardized_csv"] if paths["players_tracks_standardized_csv"].exists() else paths["all_tracks_csv"]

    _ball_df, ball_report = prepare_ball_tracks(
        video_path=video_path,
        all_tracks_csv=players_tracks_csv,
        output_csv=paths["ball_tracks_csv"],
        report_json=paths["ball_detection_report_json"],
        debug_video=paths["ball_detection_debug_video"],
        ball_trajectory_png=paths["ball_trajectory_png"],
        corrected_csv=paths["ball_tracks_corrected_csv"],
        annotations_csv=paths["ball_annotations_csv"],
        interpolation_report_json=paths["ball_interpolation_report_json"],
        pitch_config=pitch_config,
        model=args.ball_model,
        device=args.device,
        conf=args.ball_conf,
        max_frames=args.max_frames,
    )
    _pos_df, possession_report = estimate_possession(
        paths["ball_tracks_csv"],
        players_tracks_csv,
        paths["possession_timeline_csv"],
        paths["possession_report_json"],
        paths["possession_graph_png"],
        max_possession_distance_m=args.max_possession_distance_m,
    )
    _pass_df, pass_report = detect_passes(
        paths["possession_timeline_csv"],
        paths["ball_tracks_csv"],
        paths["pass_events_csv"],
        paths["pass_network_json"],
        paths["pass_network_png"],
        paths["pass_report_json"],
    )
    _shape_df, shape_report = analyze_team_shape(
        players_tracks_csv,
        paths["team_shape_timeline_csv"],
        paths["team_shape_report_json"],
        paths["formation_map_png"],
        paths["team_shape_graph_png"],
    )
    _press_df, pressing_report = calculate_pressing(
        paths["possession_timeline_csv"],
        players_tracks_csv,
        paths["pressing_timeline_csv"],
        paths["pressing_report_json"],
        paths["pressing_graph_png"],
    )
    _off_df, offside_report = estimate_offside_line(
        players_tracks_csv,
        paths["ball_tracks_csv"],
        paths["offside_line_timeline_csv"],
        paths["offside_line_preview_png"],
        paths["offside_line_report_json"],
    )
    player_tracks_report = load_json_safe(paths["players_tracks_report_json"])
    player_track_quality_report = load_json_safe(paths["player_track_quality_report_json"])
    soccernet_metadata = load_json_safe(paths["soccernet_metadata_json"])
    event_alignment_report = load_json_safe(paths["event_alignment_report_json"])
    tracking_evaluation_report = load_json_safe(paths["tracking_evaluation_report_json"])
    match_evaluation_report = load_json_safe(paths["match_analysis_evaluation_report_json"])

    report = {
        "created_at": utc_now_iso(),
        "project_name": project.get("project_name") or project_dir.name,
        "run_name": args.run_name,
        "ball_detection": ball_report,
        "ball_interpolation": load_json_safe(paths["ball_interpolation_report_json"]),
        "possession": possession_report,
        "passes": pass_report,
        "team_shape": shape_report,
        "pressing": pressing_report,
        "offside_line": offside_report,
        "player_tracks": {
            "standardized_exists": paths["players_tracks_standardized_csv"].exists(),
            "players_source": path_for_project_json(project_dir, players_tracks_csv),
            "summary": player_tracks_report,
            "quality": player_track_quality_report,
        },
        "soccernet_metadata": soccernet_metadata,
        "event_alignment": event_alignment_report,
        "evaluations": {
            "tracking": tracking_evaluation_report,
            "match_analysis": match_evaluation_report,
        },
        "outputs": {
            "ball_tracks_csv": path_for_project_json(project_dir, paths["ball_tracks_csv"]),
            "players_tracks_csv": path_for_project_json(project_dir, players_tracks_csv),
            "ball_annotations_csv": path_for_project_json(project_dir, paths["ball_annotations_csv"]),
            "ball_interpolation_report_json": path_for_project_json(project_dir, paths["ball_interpolation_report_json"]),
            "possession_timeline_csv": path_for_project_json(project_dir, paths["possession_timeline_csv"]),
            "pass_events_csv": path_for_project_json(project_dir, paths["pass_events_csv"]),
            "team_shape_timeline_csv": path_for_project_json(project_dir, paths["team_shape_timeline_csv"]),
            "pressing_timeline_csv": path_for_project_json(project_dir, paths["pressing_timeline_csv"]),
            "offside_line_timeline_csv": path_for_project_json(project_dir, paths["offside_line_timeline_csv"]),
        },
    }
    write_json(paths["match_analysis_report_json"], report)
    write_markdown(paths["match_analysis_report_md"], report)
    data = {
        "match_analysis": {
            "updated_at": report["created_at"],
            "report_json": path_for_project_json(project_dir, paths["match_analysis_report_json"]),
            "report_md": path_for_project_json(project_dir, paths["match_analysis_report_md"]),
            "summary": {
                "ball_detection_rate": ball_report.get("detection_rate"),
                "possession_unknown_rate": possession_report.get("unknown_rate"),
                "pass_event_count": pass_report.get("pass_event_count"),
                "average_pressing_intensity": pressing_report.get("average_pressing_intensity"),
                "offside_average_confidence": offside_report.get("average_confidence"),
            },
        }
    }
    if args.run_name:
        update_project_run(project, args.run_name, data)
    else:
        project.update(data)
    save_project(project_dir, project)
    return report


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(f"match analysis report: {report.get('project_name')} / {report.get('run_name') or 'project root'}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"試合解析に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
