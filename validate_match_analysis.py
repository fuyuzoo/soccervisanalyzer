from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from src.match_analysis.common import bool_series, load_json_safe, read_csv_or_empty, write_json, write_text
from src.project.project_io import ensure_project_dirs, load_project, path_for_project_json, save_project, update_project_run, utc_now_iso
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="試合解析AIの出力を検証します。")
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--min-ball-detection-rate", type=float, default=0.05)
    parser.add_argument("--min-ball-coverage-rate", type=float, default=0.30)
    parser.add_argument("--max-ball-annotation-gap", type=int, default=90)
    parser.add_argument("--max-possession-unknown-rate", type=float, default=0.70)
    return parser


def add_check(checks: list[dict[str, Any]], key: str, severity: str, message: str, value: Any = None) -> None:
    checks.append({"key": key, "severity": severity, "message": message, "value": value})


def finite_check(df: pd.DataFrame, name: str, checks: list[dict[str, Any]]) -> None:
    bad = 0
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            bad += int(np.isinf(arr).sum())
    add_check(
        checks,
        f"{name}_finite",
        "error" if bad else "ok",
        f"{name} の数値列にinfがあります。" if bad else f"{name} の数値列にinfはありません。",
        bad,
    )


def write_markdown(path, report: dict[str, Any]) -> None:
    lines = [
        "# Match Validation Report",
        "",
        f"- created_at: {report['created_at']}",
        f"- overall_status: {report['overall_status']}",
        f"- ball_manual_annotation_exists: {report.get('ball_manual_annotation_exists')}",
        f"- ball_tracks_corrected_used: {report.get('ball_tracks_corrected_used')}",
        "",
        "## Checks",
    ]
    for check in report["checks"]:
        lines.append(f"- [{check['severity']}] {check['key']}: {check['message']} ({check.get('value')})")
    lines.extend(["", "## Recommendations"])
    for item in report["recommendations"]:
        lines.append(f"- {item}")
    write_text(path, "\n".join(lines) + "\n")


def run(args: argparse.Namespace) -> dict[str, Any]:
    project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    checks: list[dict[str, Any]] = []
    recommendations: list[str] = []

    ball = read_csv_or_empty(paths["ball_tracks_csv"])
    annotations = read_csv_or_empty(paths["ball_annotations_csv"])
    possession = read_csv_or_empty(paths["possession_timeline_csv"])
    passes = read_csv_or_empty(paths["pass_events_csv"])
    shape = read_csv_or_empty(paths["team_shape_timeline_csv"])
    offside = read_csv_or_empty(paths["offside_line_timeline_csv"])
    ball_report = load_json_safe(paths["ball_detection_report_json"])
    ball_interpolation_report = load_json_safe(paths["ball_interpolation_report_json"])
    possession_report = load_json_safe(paths["possession_report_json"])
    possession_sweep_report = load_json_safe(paths["possession_threshold_sweep_report_json"])
    possession_debug_report = load_json_safe(paths["possession_debug_report_json"])
    player_tracks = read_csv_or_empty(paths["players_tracks_standardized_csv"])
    player_track_quality = read_csv_or_empty(paths["player_track_quality_csv"])
    player_tracks_report = load_json_safe(paths["players_tracks_report_json"])
    player_track_quality_report = load_json_safe(paths["player_track_quality_report_json"])
    pass_report = load_json_safe(paths["pass_report_json"])
    offside_report = load_json_safe(paths["offside_line_report_json"])

    detection_rate = float(ball_report.get("detection_rate") or 0.0)
    if detection_rate < args.min_ball_detection_rate:
        add_check(checks, "ball_detection_rate", "warning", "ボール検出率が低いです。手動疎アノテーションか専用ボールモデルを検討してください。", detection_rate)
    else:
        add_check(checks, "ball_detection_rate", "ok", "ボール検出率は最低ラインを超えています。", detection_rate)

    if not ball.empty and {"ball_x", "ball_y"}.issubset(ball.columns):
        detected = ball[bool_series(ball, "detected_flag")].copy()
        jumps: list[float] = []
        if len(detected) >= 2:
            dx = pd.to_numeric(detected["ball_x"], errors="coerce").diff()
            dy = pd.to_numeric(detected["ball_y"], errors="coerce").diff()
            jumps = np.sqrt(dx * dx + dy * dy).dropna().tolist()
        max_jump = float(max(jumps)) if jumps else 0.0
        add_check(
            checks,
            "ball_max_jump_px",
            "warning" if max_jump > 500 else "ok",
            "ボール座標ジャンプが大きいです。" if max_jump > 500 else "ボール座標ジャンプは大きくありません。",
            max_jump,
        )
        finite_check(ball, "ball_tracks", checks)
        source_distribution = ball["source"].fillna("unknown").astype(str).value_counts().to_dict() if "source" in ball.columns else {}
        add_check(checks, "ball_source_distribution", "ok", "ball_tracks.csvのsource分布です。", {str(key): int(value) for key, value in source_distribution.items()})
        detected_mask = bool_series(ball, "detected_flag")
        ball_m_coverage = float(((ball.get("ball_x_m", pd.Series(index=ball.index)).notna()) & (ball.get("ball_y_m", pd.Series(index=ball.index)).notna()) & detected_mask).sum() / max(1, int(detected_mask.sum())))
        add_check(
            checks,
            "ball_pitch_coordinate_coverage",
            "warning" if detected_mask.any() and ball_m_coverage < 0.8 else "ok",
            "検出済みボールのpitch座標カバレッジが低いです。pitch_config.jsonとホモグラフィを確認してください。" if detected_mask.any() and ball_m_coverage < 0.8 else "検出済みボールのpitch座標カバレッジは十分です。",
            ball_m_coverage,
        )
    else:
        add_check(checks, "ball_tracks_csv", "warning", "ball_tracks.csvが空、またはball_x/ball_y列がありません。")

    manual_annotation_exists = not annotations.empty
    add_check(
        checks,
        "manual_ball_annotation",
        "ok" if manual_annotation_exists else "warning",
        "ball_annotations.csvがあります。" if manual_annotation_exists else "ball_annotations.csvがありません。遠景では手動疎アノテーションを推奨します。",
        int(len(annotations)),
    )
    corrected_used = paths["ball_tracks_corrected_csv"].exists()
    add_check(
        checks,
        "ball_tracks_corrected_used",
        "ok" if corrected_used else "warning",
        "ball_tracks_corrected.csvが優先入力として存在します。" if corrected_used else "ball_tracks_corrected.csvはありません。必要に応じて手動補正CSVを作成してください。",
        str(paths["ball_tracks_corrected_csv"]),
    )

    if ball_interpolation_report:
        coverage_rate = float(ball_interpolation_report.get("coverage_rate") or ball_interpolation_report.get("detection_rate") or 0.0)
        max_gap_frames = int(ball_interpolation_report.get("max_gap_frames") or 0)
        add_check(
            checks,
            "ball_coverage_rate",
            "warning" if coverage_rate < args.min_ball_coverage_rate else "ok",
            "ボール軌跡のカバレッジが低いです。手動点を増やしてください。" if coverage_rate < args.min_ball_coverage_rate else "ボール軌跡のカバレッジは最低ラインを超えています。",
            coverage_rate,
        )
        add_check(
            checks,
            "ball_annotation_max_gap",
            "warning" if max_gap_frames > args.max_ball_annotation_gap else "ok",
            "手動点の間隔が長すぎる区間があります。" if max_gap_frames > args.max_ball_annotation_gap else "手動点の最大間隔は許容範囲です。",
            max_gap_frames,
        )
        for index, warning in enumerate(ball_interpolation_report.get("warnings") or []):
            add_check(checks, f"ball_interpolation_warning_{index + 1}", "warning", str(warning))
    else:
        add_check(checks, "ball_interpolation_report", "warning", "ball_interpolation_report.jsonがありません。detect_ball.pyを実行してください。")

    unknown_rate = float(possession_report.get("unknown_rate") or 1.0)
    max_possession_distance_m = float(possession_report.get("max_possession_distance_m") or 0.0)
    nearest_p50 = possession_report.get("nearest_player_distance_median")
    nearest_p90 = possession_report.get("nearest_player_distance_p90")
    add_check(
        checks,
        "possession_nearest_distance",
        "ok",
        "nearest player distanceの中央値/p90です。",
        {"p50": nearest_p50, "p90": nearest_p90, "unit": "m" if possession_report.get("coordinate_system_used") == "pitch_m" else "px"},
    )
    coordinate_system_used = str(possession_report.get("coordinate_system_used") or "unknown")
    ball_has_pitch = bool(not ball.empty and {"ball_x_m", "ball_y_m"}.issubset(ball.columns) and ball["ball_x_m"].notna().any() and ball["ball_y_m"].notna().any())
    players = read_csv_or_empty(paths["all_tracks_csv"])
    players_have_pitch = bool(not players.empty and {"pitch_x_m", "pitch_y_m"}.issubset(players.columns) and players["pitch_x_m"].notna().any() and players["pitch_y_m"].notna().any())
    mismatch = bool((ball_has_pitch and players_have_pitch and coordinate_system_used != "pitch_m") or (coordinate_system_used == "pitch_m" and not (ball_has_pitch and players_have_pitch)))
    add_check(
        checks,
        "possession_coordinate_system",
        "warning" if mismatch else "ok",
        "possessionの座標系選択に不整合があります。ボールと選手が同じ座標系で比較されているか確認してください。" if mismatch else f"possessionは {coordinate_system_used} 座標で比較しています。",
        {
            "coordinate_system_used": coordinate_system_used,
            "ball_has_pitch": ball_has_pitch,
            "players_have_pitch": players_have_pitch,
            "ball_columns_used": possession_report.get("ball_columns_used"),
            "player_columns_used": possession_report.get("player_columns_used"),
        },
    )
    if unknown_rate > args.max_possession_unknown_rate:
        add_check(checks, "possession_unknown_rate", "warning", "possession unknown率が高いです。ボール検出とteam_labelを確認してください。", unknown_rate)
    else:
        add_check(checks, "possession_unknown_rate", "ok", "possession unknown率は許容範囲です。", unknown_rate)
    if unknown_rate > args.max_possession_unknown_rate and max_possession_distance_m <= 6.0:
        add_check(
            checks,
            "possession_threshold_too_strict",
            "warning",
            "max_possession_distance_mが6m以下でunknown率が高いです。閾値が厳しい可能性があります。",
            {"max_possession_distance_m": max_possession_distance_m, "unknown_rate": unknown_rate, "nearest_p50": nearest_p50, "nearest_p90": nearest_p90},
        )
    if possession_sweep_report:
        add_check(
            checks,
            "possession_threshold_sweep",
            "ok",
            "possession threshold sweepの推奨閾値です。",
            {"recommended_threshold_m": possession_sweep_report.get("recommended_threshold_m")},
        )
    nearest_median_value = None
    try:
        nearest_median_value = float(nearest_p50) if nearest_p50 is not None else None
    except Exception:
        nearest_median_value = None
    if unknown_rate > args.max_possession_unknown_rate and nearest_median_value is not None and nearest_median_value > max(10.0, max_possession_distance_m):
        debug_command = f"python debug_possession.py --project {args.project}"
        if args.run_name:
            debug_command += f" --run-name {args.run_name}"
        debug_command += f" --threshold-m {max_possession_distance_m or 12.0}"
        add_check(
            checks,
            "possession_debug_recommended",
            "warning",
            "possession unknown率が高く、最寄り選手距離の中央値も大きいです。閾値を上げる前にボール位置・選手位置・ピッチ変換のズレを確認してください。",
            {
                "unknown_rate": unknown_rate,
                "nearest_player_distance_median": nearest_median_value,
                "command": debug_command,
            },
        )
        recommendations.append(
            "possession unknownが多い場合は、threshold sweepの次に debug_possession.py を実行し、ball annotation と pitch_warp_preview.png を確認してください。"
        )
    if possession_debug_report:
        add_check(
            checks,
            "possession_debug_report",
            "ok" if possession_debug_report.get("suspected_issue") == "ok" else "warning",
            "possession_debug_report.json が見つかりました。suspected_issueを確認してください。",
            {
                "suspected_issue": possession_debug_report.get("suspected_issue"),
                "distance_stats": possession_debug_report.get("distance_stats"),
            },
        )
    if player_tracks.empty:
        add_check(
            checks,
            "players_tracks_standardized",
            "warning",
            "players_tracks_standardized.csv が未生成です。研究用の全選手分析では standardize_all_tracks.py を先に実行してください。",
            str(paths["players_tracks_standardized_csv"]),
        )
        recommendations.append("全選手分析の前に standardize_all_tracks.py を実行してください。")
    else:
        frame_counts = player_tracks.groupby("frame_index")["track_id"].nunique() if {"frame_index", "track_id"}.issubset(player_tracks.columns) else pd.Series(dtype=float)
        average_players = float(frame_counts.mean()) if not frame_counts.empty else 0.0
        team_unknown_rate = float(player_tracks.get("team_label", pd.Series("unknown", index=player_tracks.index)).fillna("unknown").astype(str).eq("unknown").mean())
        pitch_coverage = (
            float(player_tracks[["pitch_x_m", "pitch_y_m"]].notna().all(axis=1).mean())
            if {"pitch_x_m", "pitch_y_m"}.issubset(player_tracks.columns)
            else 0.0
        )
        bad_rate = float(player_track_quality_report.get("bad_rate") or 0.0)
        if player_track_quality.empty and not player_track_quality_report:
            bad_rate = 0.0
        add_check(
            checks,
            "players_tracks_standardized",
            "ok",
            "players_tracks_standardized.csv が生成されています。",
            {
                "rows": int(len(player_tracks)),
                "tracks": int(player_tracks["track_id"].nunique()) if "track_id" in player_tracks.columns else 0,
                "average_players_per_frame": average_players,
                "team_unknown_rate": team_unknown_rate,
                "pitch_coordinate_coverage": pitch_coverage,
                "bad_track_rate": bad_rate,
            },
        )
        if team_unknown_rate > 0.5:
            add_check(checks, "player_team_unknown_rate", "warning", "team_label unknown率が高いです。チーム分類設定とSAM診断結果を確認してください。", team_unknown_rate)
        if pitch_coverage < 0.8:
            add_check(checks, "player_pitch_coordinate_coverage", "warning", "全選手トラックのpitch座標coverageが低いです。pitch_configと標準化結果を確認してください。", pitch_coverage)
        if bad_rate > 0.3:
            add_check(checks, "player_track_quality_bad_rate", "warning", "bad品質のtrackが多いです。短いtrack、jump、pitch外座標を確認してください。", bad_rate)
    if not possession.empty:
        finite_check(possession, "possession_timeline", checks)

    candidate_count = int(pass_report.get("candidate_count") or 0)
    total_passes = int(pass_report.get("pass_event_count") or 0)
    if total_passes > max(30, len(possession) * 0.20):
        add_check(checks, "pass_candidate_count", "warning", "pass candidateが多すぎます。possession平滑化や距離条件を調整してください。", total_passes)
    else:
        add_check(checks, "pass_candidate_count", "ok", "pass candidate数に大きな破綻は見えません。", {"total": total_passes, "candidate": candidate_count})

    if shape.empty:
        add_check(checks, "team_shape", "warning", "team_shape_timeline.csvが空です。all_tracks.csvのpitch座標とteam_labelを確認してください。")
    else:
        low_people = int((pd.to_numeric(shape.get("player_count", pd.Series(0)), errors="coerce") < 5).sum())
        add_check(
            checks,
            "team_shape_player_count",
            "warning" if low_people > len(shape) * 0.5 else "ok",
            "team shapeに必要な人数が不足しているフレームが多いです。" if low_people > len(shape) * 0.5 else "team shape人数は最低限あります。",
            low_people,
        )
        finite_check(shape, "team_shape", checks)

    offside_conf = float(offside_report.get("average_confidence") or 0.0)
    add_check(
        checks,
        "offside_line_confidence",
        "warning" if offside_conf < 0.4 else "ok",
        "offside line confidenceが低いです。" if offside_conf < 0.4 else "offside line confidenceは最低限あります。",
        offside_conf,
    )
    if not offside.empty:
        finite_check(offside, "offside_line", checks)

    if any(check["severity"] == "error" for check in checks):
        status = "error"
        recommendations.append("error項目があります。試合解析結果は研究用候補としても再確認してください。")
    elif any(check["severity"] == "warning" for check in checks):
        status = "warning"
        recommendations.append("warning項目があります。特にボール軌跡、手動点の間隔、team_labelを確認してください。")
    else:
        status = "ok"
        recommendations.append("主要な試合解析チェックは通過しました。")

    report = {
        "created_at": utc_now_iso(),
        "overall_status": status,
        "project": str(project_dir),
        "run_name": args.run_name,
        "ball_manual_annotation_exists": manual_annotation_exists,
        "ball_tracks_corrected_used": corrected_used,
        "ball_interpolation": ball_interpolation_report,
        "checks": checks,
        "recommendations": recommendations,
    }
    write_json(paths["match_validation_report_json"], report)
    write_markdown(paths["match_validation_report_md"], report)
    data = {
        "match_validation": {
            "updated_at": report["created_at"],
            "overall_status": status,
            "report_json": path_for_project_json(project_dir, paths["match_validation_report_json"]),
            "report_md": path_for_project_json(project_dir, paths["match_validation_report_md"]),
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
        print_info(f"match validation: {report['overall_status']}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"試合解析検証に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
