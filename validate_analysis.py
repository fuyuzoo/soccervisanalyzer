from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.project.project_io import (
    ensure_project_dirs,
    get_project_paths,
    load_project,
    path_for_project_json,
    save_project,
    update_project_run,
    utc_now_iso,
)
from src.utils import AppError, configure_utf8_stdio, load_json, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="分析結果の妥当性を検査し、距離・速度・ゾーン・ポジション・スプリントの警告を出します。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="projects/<name>/runs/<run-name> を対象にする")
    parser.add_argument("--max-human-speed-km-h", type=float, default=40.0, help="人間の走行速度として警告する上限")
    parser.add_argument("--extreme-speed-km-h", type=float, default=45.0, help="分析破綻の可能性が高い速度")
    parser.add_argument("--pitch-outside-warning-rate", type=float, default=0.05, help="ピッチ範囲外座標率の警告しきい値")
    parser.add_argument("--pitch-outside-error-rate", type=float, default=0.20, help="ピッチ範囲外座標率のエラーしきい値")
    parser.add_argument("--lost-warning-rate", type=float, default=0.25, help="position confidenceを下げ始めるlost率")
    return parser


def safe_load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return load_json(path)
    except Exception:
        return {}


def bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    series = df[column]
    if series.dtype == bool:
        return series.fillna(False)
    return series.fillna(False).astype(str).str.lower().isin({"true", "1", "yes", "y"})


def finite_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def choose_analyzed_csv(paths: dict[str, Path], root_paths: dict[str, Path] | None = None) -> Path:
    candidates = [paths["track_analyzed_csv"]]
    if root_paths is not None:
        candidates.append(root_paths["track_analyzed_csv"])
    for path in candidates:
        if path.exists():
            return path
    raise AppError(
        "分析済みCSVが見つかりません。先に analyze_track.py を実行してください。\n"
        f"確認先: {paths['track_analyzed_csv']}"
    )


def time_span_sec(df: pd.DataFrame) -> float:
    if "time_sec" in df.columns:
        time_sec = pd.to_numeric(df["time_sec"], errors="coerce").dropna()
        if len(time_sec) >= 2:
            return float(max(0.0, time_sec.max() - time_sec.min()))
    if "fps" in df.columns and "frame_index" in df.columns:
        fps = finite_numeric(df, "fps").dropna()
        frames = finite_numeric(df, "frame_index").dropna()
        if not fps.empty and not frames.empty and float(fps.iloc[0]) > 0:
            return float((frames.max() - frames.min()) / float(fps.iloc[0]))
    return float(len(df) / 30.0)


def severity_rank(severity: str) -> int:
    return {"ok": 0, "info": 1, "warning": 2, "error": 3}.get(severity, 0)


def math_is_finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except Exception:
        return False


def add_check(checks: list[dict[str, Any]], key: str, severity: str, message: str, value: Any = None) -> None:
    checks.append({"key": key, "severity": severity, "message": message, "value": value})


def load_pitch_dimensions(paths: dict[str, Path], project: dict[str, Any]) -> tuple[float, float, str]:
    pitch_config = safe_load_json(paths["pitch_config_json"])
    if not pitch_config:
        pitch_config = project.get("pitch", {}) if isinstance(project.get("pitch"), dict) else {}
    width = float(pitch_config.get("pitch_width_m") or project.get("pitch", {}).get("pitch_width_m") or 105.0)
    height = float(pitch_config.get("pitch_height_m") or project.get("pitch", {}).get("pitch_height_m") or 68.0)
    quality = str(pitch_config.get("calibration_quality") or project.get("pitch", {}).get("calibration_quality") or "unknown")
    return width, height, quality


def validate(
    df: pd.DataFrame,
    paths: dict[str, Path],
    project: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    recommendations: list[str] = []

    summary = safe_load_json(paths["summary_json"])
    zone = safe_load_json(paths["zone_statistics_json"])
    position = safe_load_json(paths["position_estimation_json"])
    sprint = safe_load_json(paths["sprint_report_json"])
    activity = safe_load_json(paths["activity_report_json"])
    speed_profile = safe_load_json(paths["speed_profile_json"])
    position_stability_report = safe_load_json(paths["position_stability_json"])
    zone_transition = safe_load_json(paths["zone_transition_json"])
    pitch_width_m, pitch_height_m, calibration_quality = load_pitch_dimensions(paths, project)

    duration = time_span_sec(df)
    lost = bool_series(df, "lost_flag")
    lost_ratio = float(lost.mean()) if len(df) else 0.0
    valid = ~lost
    speed = finite_numeric(df, "speed_km_h")
    acceleration = finite_numeric(df, "acceleration_m_s2")
    direction_change = finite_numeric(df, "direction_change_deg")
    distance_source = summary.get("total_distance_m")
    if distance_source is None:
        distance_source = activity.get("total_distance_m")
    if distance_source is None:
        distance_source = float(np.nansum(finite_numeric(df, "distance_from_prev_m").to_numpy(dtype=float)))
    total_distance = float(distance_source)
    if not math_is_finite(total_distance):
        total_distance = 0.0

    max_speed_source = summary.get("max_speed_km_h")
    if max_speed_source is None:
        max_speed_source = activity.get("max_speed_km_h")
    if max_speed_source is None:
        finite_speed = speed.replace([np.inf, -np.inf], np.nan).dropna()
        max_speed_source = float(finite_speed.max()) if not finite_speed.empty else 0.0
    max_speed = float(max_speed_source)
    if not math_is_finite(max_speed):
        max_speed = 0.0

    distance_limit = max(120.0, duration * 12.0)
    if total_distance > distance_limit:
        add_check(
            checks,
            "total_distance_m",
            "warning",
            "総移動距離がrun時間に対して大きすぎます。ピッチ変換、速度外れ値、ID飛びを確認してください。",
            {"total_distance_m": total_distance, "duration_sec": duration, "warning_limit_m": distance_limit},
        )
    else:
        add_check(checks, "total_distance_m", "ok", "総移動距離はrun時間に対して大きな破綻は見えません。", total_distance)

    if max_speed >= args.extreme_speed_km_h:
        add_check(checks, "max_speed_km_h", "error", "最高速度が極端です。ID飛びまたはホモグラフィ誤差の可能性が高いです。", max_speed)
    elif max_speed >= args.max_human_speed_km_h:
        add_check(checks, "max_speed_km_h", "warning", "最高速度が人間の走行速度として高すぎます。外れ値補正を確認してください。", max_speed)
    else:
        add_check(checks, "max_speed_km_h", "ok", "最高速度は大きな破綻なしです。", max_speed)

    speed_values = speed.to_numpy(dtype=float)
    bad_speed_count = int(np.isnan(speed_values).sum() + np.isinf(speed_values).sum())
    add_check(
        checks,
        "speed_finite",
        "error" if bad_speed_count else "ok",
        "speed_km_h に NaN/inf があります。" if bad_speed_count else "speed_km_h に NaN/inf はありません。",
        bad_speed_count,
    )


    accel_values = acceleration.to_numpy(dtype=float)
    bad_accel_count = int(np.isnan(accel_values).sum() + np.isinf(accel_values).sum())
    finite_accel = acceleration.replace([np.inf, -np.inf], np.nan).dropna()
    peak_accel = float(finite_accel.max()) if not finite_accel.empty else 0.0
    peak_decel = float(finite_accel.min()) if not finite_accel.empty else 0.0
    if bad_accel_count:
        add_check(checks, "acceleration_finite", "error", "acceleration_m_s2 に NaN/inf があります。", bad_accel_count)
    elif peak_accel > 8.0 or peak_decel < -10.0:
        add_check(
            checks,
            "acceleration_range",
            "warning",
            "加速度または減速度が大きすぎます。速度平滑化やID飛びを確認してください。",
            {"peak_acceleration_m_s2": peak_accel, "peak_deceleration_m_s2": peak_decel},
        )
    else:
        add_check(checks, "acceleration_range", "ok", "加速度に大きな破綻は見えません。", {"peak": peak_accel, "min": peak_decel})

    finite_direction = direction_change.replace([np.inf, -np.inf], np.nan)
    bad_direction_count = int(finite_direction.isna().sum())
    sharp_turn_rate = float((finite_direction >= 120.0).sum() / max(1, len(finite_direction.dropna())))
    if bad_direction_count > len(df) * 0.25:
        add_check(checks, "direction_change_missing", "warning", "方向変化の欠損が多めです。pitch座標欠損を確認してください。", bad_direction_count)
    elif sharp_turn_rate > 0.25:
        add_check(checks, "direction_change_rate", "warning", "120度以上の方向変化が多すぎます。座標の揺れや補間結果を確認してください。", sharp_turn_rate)
    else:
        add_check(checks, "direction_change_rate", "ok", "方向変化の頻度に大きな破綻は見えません。", sharp_turn_rate)

    x = finite_numeric(df, "pitch_x_m")
    y = finite_numeric(df, "pitch_y_m")
    pitch_valid = valid & x.notna() & y.notna()
    outside = pitch_valid & ((x < -1.0) | (x > pitch_width_m + 1.0) | (y < -1.0) | (y > pitch_height_m + 1.0))
    outside_rate = float(outside.sum() / max(1, int(pitch_valid.sum())))
    if outside_rate >= args.pitch_outside_error_rate:
        severity = "error"
        message = "ピッチ範囲外の座標が大量にあります。キャリブレーションの点順やピッチ寸法を確認してください。"
    elif outside_rate >= args.pitch_outside_warning_rate:
        severity = "warning"
        message = "ピッチ範囲外の座標がやや多いです。斜め撮影やクリック誤差を確認してください。"
    else:
        severity = "ok"
        message = "ピッチ範囲外の座標率は許容範囲です。"
    add_check(checks, "pitch_bounds", severity, message, {"outside_rate": outside_rate, "outside_count": int(outside.sum())})

    zone_time = float(zone.get("total_valid_time_sec") or 0.0)
    time_sec = finite_numeric(df, "time_sec")
    if len(time_sec.dropna()) >= 2:
        dt = time_sec.diff()
        fallback = float(dt[dt > 0].median() or 1.0 / 30.0)
        valid_time = float(dt.fillna(fallback).clip(lower=0.0)[valid].sum())
    else:
        valid_time = duration * float(valid.mean() if len(valid) else 0.0)
    zone_diff = abs(zone_time - valid_time)
    zone_tolerance = max(1.0, valid_time * 0.15)
    if not zone:
        add_check(checks, "zone_statistics", "warning", "zone_statistics.json が未生成です。analyze_track.py を再実行してください。")
    elif zone_diff > zone_tolerance:
        add_check(
            checks,
            "zone_time_consistency",
            "warning",
            "ゾーン滞在時間の合計が解析時間とずれています。",
            {"zone_total_sec": zone_time, "valid_time_sec": valid_time, "diff_sec": zone_diff},
        )
    else:
        add_check(checks, "zone_time_consistency", "ok", "ゾーン滞在時間の合計は解析時間と概ね一致しています。")


    if not zone_transition:
        add_check(checks, "zone_transition", "warning", "zone_transition.json が未生成です。analyze_track.py を再実行してください。")
    else:
        transition_count = int(zone_transition.get("zone_transition_count") or 0)
        if transition_count > max(20, len(df) * 0.25):
            add_check(checks, "zone_transition_count", "warning", "ゾーン遷移回数が多すぎます。座標揺れやゾーン境界付近のノイズを確認してください。", transition_count)
        else:
            add_check(checks, "zone_transition_count", "ok", "ゾーン遷移回数に大きな破綻は見えません。", transition_count)

    sprint_count = int(sprint.get("sprint_count") or summary.get("sprint_count") or 0)
    sprint_rate = float(sprint_count / max(duration, 1e-6))
    if duration <= 15.0 and sprint_count > 3:
        add_check(checks, "sprint_count", "warning", "短時間runに対してスプリント回数が多すぎます。速度しきい値や速度外れ値を確認してください。", sprint_count)
    elif sprint_rate > 0.20:
        add_check(checks, "sprint_count", "warning", "スプリント頻度が高すぎます。速度推定が暴れている可能性があります。", {"sprint_count": sprint_count, "duration_sec": duration})
    else:
        add_check(checks, "sprint_count", "ok", "スプリント回数は短時間runとして大きな破綻なしです。", sprint_count)

    original_position_confidence = position.get("confidence")
    adjusted_position_confidence = original_position_confidence
    if original_position_confidence is not None and lost_ratio >= args.lost_warning_rate:
        adjusted_position_confidence = float(original_position_confidence) * max(0.0, 1.0 - lost_ratio)
        add_check(
            checks,
            "position_confidence_adjustment",
            "warning",
            "lost率が高いため、ポジション推定confidenceを検証レポート上で下げています。",
            {
                "lost_ratio": lost_ratio,
                "original_confidence": original_position_confidence,
                "adjusted_confidence": adjusted_position_confidence,
            },
        )
    else:
        add_check(checks, "lost_ratio", "ok" if lost_ratio < args.lost_warning_rate else "warning", "lost率を確認しました。", lost_ratio)

    if calibration_quality.lower() == "bad":
        add_check(checks, "calibration_quality", "error", "pitch_config の calibration_quality が bad です。距離・速度・ゾーン分析は信用しすぎないでください。", calibration_quality)
    elif calibration_quality.lower() == "warning":
        add_check(checks, "calibration_quality", "warning", "pitch_config の calibration_quality が warning です。距離・速度は参考値として扱ってください。", calibration_quality)
    else:
        add_check(checks, "calibration_quality", "ok", "pitch_config の品質に重大警告はありません。", calibration_quality)


    fatigue_index = summary.get("fatigue_index")
    if fatigue_index is None:
        add_check(checks, "fatigue_index", "warning", "Fatigue Index が未生成です。analyze_track.py を再実行してください。")
    elif not math_is_finite(fatigue_index) or not (0.0 <= float(fatigue_index) <= 100.0):
        add_check(checks, "fatigue_index", "error", "Fatigue Index が0〜100の範囲外です。", fatigue_index)
    else:
        add_check(checks, "fatigue_index", "ok", "Fatigue Index は0〜100の範囲内です。", fatigue_index)

    activity_counts = summary.get("activity_counts") or {}
    if not activity_counts:
        add_check(checks, "activity_counts", "warning", "Activity分類が未生成です。")
    else:
        idle_count = int(activity_counts.get("Idle", 0) or 0)
        if idle_count / max(1, len(df)) > 0.80 and lost_ratio < 0.25:
            add_check(checks, "activity_idle_rate", "warning", "Idle比率が高すぎます。速度列やpitch座標を確認してください。", idle_count)
        else:
            add_check(checks, "activity_distribution", "ok", "Activity割合に大きな破綻は見えません。", activity_counts)

    if not paths["movement_timeline_csv"].exists():
        add_check(checks, "movement_timeline_csv", "warning", "movement_timeline.csv が未生成です。")

    if position_stability_report:
        stability = position_stability_report.get("role_stability")
        if stability is not None and (not math_is_finite(stability) or not 0.0 <= float(stability) <= 1.0):
            add_check(checks, "position_stability", "error", "Position Stability が0〜1の範囲外です。", stability)

    if speed_profile:
        for rate_key in ["walking_rate", "jogging_rate", "running_rate", "sprint_rate"]:
            value = speed_profile.get(rate_key)
            if value is not None and (not math_is_finite(value) or not 0.0 <= float(value) <= 1.0):
                add_check(checks, rate_key, "error", f"{rate_key} が0〜1の範囲外です。", value)

    if any(check["severity"] == "error" for check in checks):
        overall = "error"
        recommendations.append("error項目があるため、このrunの距離・速度・ポジション分析は再確認してください。")
    elif any(check["severity"] == "warning" for check in checks):
        overall = "warning"
        recommendations.append("warning項目があります。動画・キャリブレーション・速度外れ値を確認してから解釈してください。")
    else:
        overall = "ok"
        recommendations.append("主要な妥当性チェックは通過しました。短時間runとして大きな破綻は見えません。")

    if outside_rate >= args.pitch_outside_warning_rate or calibration_quality.lower() in {"bad", "warning"}:
        recommendations.append("pitch_warp_preview.png と pitch_calibration_overlay.png を確認し、点を8点以上に増やすことを検討してください。")
    if max_speed >= args.max_human_speed_km_h or sprint_rate > 0.20:
        recommendations.append("speed_graph.png と track_analyzed.csv の speed_outlier_flag を確認してください。")

    return {
        "created_at": utc_now_iso(),
        "overall_status": overall,
        "duration_sec": duration,
        "frame_count": int(len(df)),
        "lost_ratio": lost_ratio,
        "total_distance_m": total_distance,
        "max_speed_km_h": max_speed,
        "pitch_width_m": pitch_width_m,
        "pitch_height_m": pitch_height_m,
        "calibration_quality": calibration_quality,
        "zone_total_time_sec": zone_time,
        "valid_time_sec": valid_time,
        "sprint_count": sprint_count,
        "fatigue_index": summary.get("fatigue_index"),
        "peak_acceleration_m_s2": peak_accel,
        "peak_deceleration_m_s2": peak_decel,
        "sharp_turn_rate": sharp_turn_rate,
        "position_estimation": {
            "estimated_position": position.get("estimated_position"),
            "original_confidence": original_position_confidence,
            "adjusted_confidence": adjusted_position_confidence,
        },
        "checks": sorted(checks, key=lambda item: severity_rank(item["severity"]), reverse=True),
        "recommendations": recommendations,
    }


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Validation Report",
        "",
        f"- created_at: {report['created_at']}",
        f"- overall_status: {report['overall_status']}",
        f"- frame_count: {report['frame_count']}",
        f"- duration_sec: {report['duration_sec']:.2f}",
        f"- lost_ratio: {report['lost_ratio']:.3f}",
        f"- total_distance_m: {report['total_distance_m']:.2f}",
        f"- max_speed_km_h: {report['max_speed_km_h']:.2f}",
        f"- calibration_quality: {report['calibration_quality']}",
        "",
        "## Checks",
    ]
    for check in report["checks"]:
        lines.append(f"- [{check['severity']}] {check['key']}: {check['message']} ({check.get('value')})")
    lines.extend(["", "## Position Confidence"])
    position = report.get("position_estimation", {})
    for key, value in position.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Recommendations"])
    for item in report["recommendations"]:
        lines.append(f"- {item}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json_utf8(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def run(args: argparse.Namespace) -> None:
    project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, run_name=args.run_name)
    root_paths = get_project_paths(project_dir)
    analyzed_csv = choose_analyzed_csv(paths, root_paths if args.run_name else None)
    try:
        df = pd.read_csv(analyzed_csv)
    except Exception as exc:
        raise AppError(f"分析済みCSVを読み込めませんでした: {analyzed_csv}") from exc
    if df.empty:
        raise AppError(f"分析済みCSVが空です: {analyzed_csv}")

    report = validate(df, paths, project, args)
    report["project"] = str(project_dir)
    report["run_name"] = args.run_name
    report["source_track_analyzed_csv"] = str(analyzed_csv)

    write_json_utf8(paths["validation_report_json"], report)
    write_markdown(paths["validation_report_md"], report)

    validation_data = {
        "updated_at": report["created_at"],
        "overall_status": report["overall_status"],
        "validation_report_json": path_for_project_json(project_dir, paths["validation_report_json"]),
        "validation_report_md": path_for_project_json(project_dir, paths["validation_report_md"]),
        "source_track_analyzed_csv": path_for_project_json(project_dir, analyzed_csv),
        "lost_ratio": report["lost_ratio"],
        "max_speed_km_h": report["max_speed_km_h"],
        "total_distance_m": report["total_distance_m"],
    }
    if args.run_name:
        update_project_run(project, args.run_name, {"validation": validation_data})
    else:
        project["validation"] = validation_data
    save_project(project_dir, project)

    print_info(f"validation report: {paths['validation_report_json']}")
    print_info(f"validation markdown: {paths['validation_report_md']}")
    print_info(f"overall_status: {report['overall_status']}")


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
        print_error(f"分析結果の検証に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
