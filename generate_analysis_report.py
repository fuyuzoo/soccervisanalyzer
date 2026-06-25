from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.mask_analytics import (
    add_mask_analytics_columns,
    summarize_mask_quality,
    summarize_role_classification,
    summarize_team_classification,
)
from src.project.project_io import (
    ensure_project_dirs,
    get_project_paths,
    load_project,
    path_for_project_json,
    save_project,
    update_project_run,
    utc_now_iso,
)
from src.utils import AppError, configure_utf8_stdio, ensure_parent_dir, load_json, print_error, print_info, save_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="追跡結果からチーム/レフリー/SAM品質をまとめた分析レポートを生成します。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="projects/<name>/runs/<run-name> を対象にする")
    parser.add_argument("--track-csv", help="明示的に解析するCSV。未指定なら優先順位で自動選択")
    return parser


def pick_track_csv(paths: dict[str, Path], explicit: str | None) -> tuple[Path, str]:
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise AppError(f"指定されたtrack CSVが見つかりません: {path}")
        return path, "explicit"

    candidates = [
        ("corrected", paths["tracks_corrected_csv"]),
        ("interpolated", paths["tracks_interpolated_csv"]),
        ("sam_assisted", paths["cache_dir"] / "tracks_sam_assisted.csv"),
        ("raw", paths["tracks_raw_csv"]),
        ("all_tracks", paths["all_tracks_csv"]),
    ]
    for label, path in candidates:
        if path.exists():
            return path, label
    raise AppError(
        "解析できるCSVが見つかりません。先に run_tracker.py を実行してください。\n"
        f"確認先: {paths['cache_dir']}"
    )


def safe_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return load_json(path)
    except Exception:
        return {}


def bool_count(df: pd.DataFrame, column: str) -> int:
    if column not in df.columns:
        return 0
    values = df[column]
    if values.dtype == bool:
        return int(values.fillna(False).sum())
    return int(values.fillna(False).astype(str).str.lower().isin({"1", "true", "yes", "y"}).sum())


def tracking_summary(df: pd.DataFrame, track_log: dict[str, Any]) -> dict[str, Any]:
    total = int(len(df))
    lost_count = bool_count(df, "lost_flag")
    success_rate = float((total - lost_count) / total) if total else 0.0
    target_score = pd.to_numeric(df.get("target_score", pd.Series(dtype="float64")), errors="coerce")
    return {
        "source_total_rows": total,
        "total_processed_frames": int(track_log.get("total_processed_frames") or track_log.get("processed_frames") or total),
        "lost_frame_count": int(track_log.get("lost_frame_count", lost_count)),
        "tracking_success_rate": float(track_log.get("tracking_success_rate", success_rate)),
        "average_target_score": float(target_score.mean()) if not target_score.dropna().empty else None,
        "use_sam_mask": bool(track_log.get("use_sam_mask", False)),
        "sam_score_mode": track_log.get("sam_score_mode"),
        "sam_weight": track_log.get("sam_weight"),
    }


def interpolation_summary(df: pd.DataFrame, interpolation_log: dict[str, Any]) -> dict[str, Any]:
    return {
        "interpolated_frame_count": bool_count(df, "interpolated_flag"),
        "original_lost_frame_count": bool_count(df, "original_lost_flag"),
        "lost_segment_count": len(interpolation_log.get("segments", [])) if isinstance(interpolation_log, dict) else 0,
        "log_available": bool(interpolation_log),
    }


def build_recommendations(
    tracking: dict[str, Any],
    team: dict[str, Any],
    role: dict[str, Any],
    sam: dict[str, Any],
) -> list[str]:
    recommendations: list[str] = []
    if (sam.get("sam_usage_rate") or 0.0) <= 0.0:
        recommendations.append("SAM特徴が記録されていません。mask品質評価を行う場合は --use-sam-mask を有効にしてください。")
    if (sam.get("average_mask_quality_score") or 0.0) < 0.6 and (sam.get("mask_available_count") or 0) > 0:
        recommendations.append("平均mask qualityが低めです。遠景や重なり区間ではSAM特徴を分類の参考値に留めてください。")
    if (sam.get("average_mask_person_ratio") or 0.0) < 0.45 and (sam.get("mask_available_count") or 0) > 0:
        recommendations.append("mask_person_ratioが低めです。bbox内の芝背景や隣接選手が多い可能性があります。")
    if (team.get("unknown_rate") or 0.0) > 0.35:
        recommendations.append("team unknown率が高めです。対象チーム色の初期ROIや照明条件を見直してください。")
    if (role.get("unknown_count") or 0) > max(10, (role.get("total_rows") or 0) * 0.25):
        recommendations.append("role unknownが多めです。レフリー色ルールの閾値調整候補です。")
    if (tracking.get("tracking_success_rate") or 0.0) < 0.85:
        recommendations.append("追跡成功率が低めです。SAMをscoreへ入れる前にstrict lockやlost補間で安全側に調整してください。")
    if not recommendations:
        recommendations.append("現状の分析値に大きな警告はありません。SAMは引き続き診断・分類補助として扱うのが安全です。")
    return recommendations


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Analysis Report",
        "",
        f"- generated_at: {report['created_at']}",
        f"- project: {report['project_name']}",
        f"- run_name: {report.get('run_name') or '-'}",
        f"- source_track_file: {report['source_track_file']}",
        "",
        "## Tracking Summary",
    ]
    for key, value in report["tracking_summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Interpolation Summary"])
    for key, value in report["interpolation_summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Team Summary"])
    for key, value in report["team_summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Role Summary"])
    for key, value in report["role_summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## SAM Summary"])
    for key, value in report["sam_summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Position Summary"])
    for key, value in report.get("position_summary", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Zone Summary"])
    zone_summary = report.get("zone_summary", {})
    for key in ["most_occupied_zone", "zone_transition_count", "total_valid_time_sec", "attack_direction"]:
        if key in zone_summary:
            lines.append(f"- {key}: {zone_summary.get(key)}")
    for zone_name, zone_data in (zone_summary.get("zones") or {}).items():
        lines.append(
            f"- {zone_name}: {zone_data.get('dwell_time_sec', 0):.2f}s "
            f"({zone_data.get('dwell_rate', 0):.2%})"
        )
    lines.extend(["", "## Sprint Summary"])
    for key, value in report.get("sprint_summary", {}).items():
        if key != "events":
            lines.append(f"- {key}: {value}")
    lines.extend(["", "## Activity Summary"])
    for key, value in report.get("activity_summary", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Movement Summary"])
    movement_summary = report.get("movement_summary", {})
    for key in [
        "average_acceleration_m_s2",
        "peak_acceleration_m_s2",
        "peak_deceleration_m_s2",
        "direction_change_count",
        "sharp_turn_count",
        "stop_count",
        "fatigue_index",
        "position_stability",
    ]:
        if key in movement_summary:
            lines.append(f"- {key}: {movement_summary.get(key)}")
    lines.extend(["", "## Speed Profile"])
    for key, value in report.get("speed_profile", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Position Stability"])
    for key, value in report.get("position_stability", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Direction Analysis"])
    direction_bins = movement_summary.get("direction_change_angle_bins") or {}
    if direction_bins:
        for key, value in direction_bins.items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append("- direction_change_angle_bins: 未生成")
    lines.extend(["", "## Acceleration Analysis"])
    lines.append(f"- average_acceleration_m_s2: {movement_summary.get('average_acceleration_m_s2')}")
    lines.append(f"- peak_acceleration_m_s2: {movement_summary.get('peak_acceleration_m_s2')}")
    lines.append(f"- peak_deceleration_m_s2: {movement_summary.get('peak_deceleration_m_s2')}")
    lines.extend(["", "## Transition Analysis"])
    transition = report.get("zone_transition", {})
    lines.append(f"- zone_transition_count: {transition.get('zone_transition_count')}")
    for item in transition.get("top_transitions", [])[:10]:
        lines.append(f"- {item.get('from')} -> {item.get('to')}: {item.get('count')}")
    lines.extend(["", "## Fatigue Index"])
    lines.append(f"- fatigue_index: {report.get('fatigue_index')}")
    fatigue_components = movement_summary.get("fatigue_components") or {}
    for key, value in fatigue_components.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Recommendations"])
    for item in report["recommendations"]:
        lines.append(f"- {item}")
    ensure_parent_dir(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, run_name=args.run_name)
    track_csv, source_label = pick_track_csv(paths, args.track_csv)
    print_info(f"解析CSV: {track_csv} ({source_label})")

    df = pd.read_csv(track_csv)
    enriched = add_mask_analytics_columns(df)
    enriched.to_csv(paths["mask_analytics_csv"], index=False, encoding="utf-8-sig")

    track_log = safe_json(paths["track_log_json"])
    interpolation_log = safe_json(paths["interpolation_log_json"])
    tracking = tracking_summary(enriched, track_log)
    interpolation = interpolation_summary(enriched, interpolation_log)
    team = summarize_team_classification(enriched)
    role = summarize_role_classification(enriched)
    sam = summarize_mask_quality(enriched)
    zone = safe_json(paths["zone_statistics_json"])
    position = safe_json(paths["position_estimation_json"])
    sprint = safe_json(paths["sprint_report_json"])
    activity = safe_json(paths["activity_report_json"])
    speed_profile = safe_json(paths["speed_profile_json"])
    position_stability = safe_json(paths["position_stability_json"])
    zone_transition = safe_json(paths["zone_transition_json"])
    movement_network = safe_json(paths["movement_network_json"])
    movement_timeline_available = paths["movement_timeline_csv"].exists()
    recommendations = build_recommendations(tracking, team, role, sam)
    if not zone:
        recommendations.append("ゾーン分析が未生成です。先に analyze_track.py --project ... を実行してください。")
    if not sprint:
        recommendations.append("スプリント分析が未生成です。先に analyze_track.py --project ... を実行してください。")

    team_report = {
        "created_at": utc_now_iso(),
        "source_track_file": str(track_csv),
        **team,
    }
    role_report = {
        "created_at": utc_now_iso(),
        "source_track_file": str(track_csv),
        **role,
    }
    report = {
        "created_at": utc_now_iso(),
        "project_name": project.get("project_name") or project_dir.name,
        "project_dir": str(project_dir),
        "run_name": args.run_name,
        "source_track_file": str(track_csv),
        "source_track_type": source_label,
        "mask_analytics_csv": str(paths["mask_analytics_csv"]),
        "tracking_summary": tracking,
        "interpolation_summary": interpolation,
        "team_summary": team,
        "role_summary": role,
        "sam_summary": sam,
        "position_summary": position,
        "zone_summary": zone,
        "sprint_summary": sprint,
        "activity_summary": activity,
        "movement_summary": safe_json(paths["summary_json"]),
        "speed_profile": speed_profile,
        "position_stability": position_stability,
        "zone_transition": zone_transition,
        "movement_network": movement_network,
        "movement_timeline_available": movement_timeline_available,
        "fatigue_index": safe_json(paths["summary_json"]).get("fatigue_index"),
        "recommendations": recommendations,
    }

    save_json(paths["team_classification_report_json"], team_report)
    save_json(paths["role_classification_report_json"], role_report)
    save_json(paths["analysis_report_json"], report)
    write_markdown(paths["analysis_report_md"], report)

    if args.run_name:
        update_project_run(
            project,
            args.run_name,
            {
                "analysis_report": {
                    "analysis_report_json": path_for_project_json(project_dir, paths["analysis_report_json"]),
                    "analysis_report_md": path_for_project_json(project_dir, paths["analysis_report_md"]),
                    "team_classification_report_json": path_for_project_json(
                        project_dir, paths["team_classification_report_json"]
                    ),
                    "role_classification_report_json": path_for_project_json(
                        project_dir, paths["role_classification_report_json"]
                    ),
                    "mask_analytics_csv": path_for_project_json(project_dir, paths["mask_analytics_csv"]),
                    "sam_summary": sam,
                    "team_summary": team,
                    "role_summary": role,
                    "position_summary": position,
                    "zone_summary": zone,
                    "sprint_summary": sprint,
                    "activity_summary": activity,
                }
            },
        )
    else:
        project["analysis_report"] = {
            "analysis_report_json": path_for_project_json(project_dir, paths["analysis_report_json"]),
            "analysis_report_md": path_for_project_json(project_dir, paths["analysis_report_md"]),
            "team_classification_report_json": path_for_project_json(project_dir, paths["team_classification_report_json"]),
            "role_classification_report_json": path_for_project_json(project_dir, paths["role_classification_report_json"]),
            "mask_analytics_csv": path_for_project_json(project_dir, paths["mask_analytics_csv"]),
            "sam_summary": sam,
            "team_summary": team,
            "role_summary": role,
            "position_summary": position,
            "zone_summary": zone,
            "sprint_summary": sprint,
            "activity_summary": activity,
        }
    save_project(project_dir, project)

    print_info(f"mask analytics CSV: {paths['mask_analytics_csv']}")
    print_info(f"team report: {paths['team_classification_report_json']}")
    print_info(f"role report: {paths['role_classification_report_json']}")
    print_info(f"analysis report: {paths['analysis_report_json']}")
    print_info(f"markdown report: {paths['analysis_report_md']}")


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(args)
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"分析レポート生成に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
