from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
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
from src.utils import AppError, configure_utf8_stdio, ensure_parent_dir, print_error, print_info, save_json


SAM_TRACK_FILENAMES = [
    "tracks_sam_assisted.csv",
    "tracks_sam_interpolated.csv",
    "tracks_sam.csv",
]
LOWER_IS_BETTER = {"lost_frame_count", "lost_ratio", "interpolated_frame_count", "processing_time_sec"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SAMなし/ありの追跡結果を比較し、定量レポートとグラフを作成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="project/runs/<run-name>/ のcache/outputsを使う")
    parser.add_argument("--baseline-csv", help="SAMなし通常トラッキングCSV。未指定なら corrected/interpolated/raw の順で自動選択")
    parser.add_argument("--sam-track-csv", help="SAM補助ありトラッキングCSV。未指定なら cache/tracks_sam_assisted.csv などを探す")
    parser.add_argument("--sam-features-csv", help="sam_mask_features.csv。未指定ならcacheから自動選択し、SAM使用箇所の補助に使う")
    return parser


def as_bool_series(series: pd.Series | None, index: pd.Index | None = None) -> pd.Series:
    if series is None:
        return pd.Series(False, index=index)
    if series.dtype == bool:
        return series.fillna(False)
    text = series.fillna(False).astype(str).str.strip().str.lower()
    return text.isin(["true", "1", "1.0", "yes", "y"])


def numeric_mean(df: pd.DataFrame, candidates: list[str]) -> float | None:
    for column in candidates:
        if column in df:
            values = pd.to_numeric(df[column], errors="coerce").dropna()
            if not values.empty:
                return float(values.mean())
    return None


def numeric_max(df: pd.DataFrame, candidates: list[str]) -> float | None:
    for column in candidates:
        if column in df:
            values = pd.to_numeric(df[column], errors="coerce").dropna()
            if not values.empty:
                return float(values.max())
    return None


def first_text_value(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for column in candidates:
        if column in df:
            values = df[column].dropna().astype(str)
            if not values.empty:
                return str(values.iloc[0])
    return None


def first_numeric_value(df: pd.DataFrame, candidates: list[str]) -> float | None:
    for column in candidates:
        if column in df:
            values = pd.to_numeric(df[column], errors="coerce").dropna()
            if not values.empty:
                return float(values.iloc[0])
    return None


def load_track_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise AppError(f"{label} が見つかりません: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise AppError(f"{label} を読み込めませんでした: {path}") from exc
    if df.empty:
        raise AppError(f"{label} が空です: {path}")
    if "frame_index" not in df:
        raise AppError(f"{label} に frame_index 列がありません: {path}")
    if "lost_flag" not in df:
        df["lost_flag"] = False
    return df.sort_values("frame_index").reset_index(drop=True)


def first_existing(paths: list[Path]) -> Path | None:
    return next((path for path in paths if path.exists()), None)


def resolve_input_path(project_dir: Path, path_value: str | None) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    return path if path.is_absolute() else project_dir / path


def choose_baseline_csv(paths: dict[str, Path], fallback_paths: dict[str, Path] | None, explicit: Path | None) -> Path:
    if explicit:
        if not explicit.exists():
            raise AppError(f"指定されたSAMなしCSVが見つかりません: {explicit}")
        return explicit
    if fallback_paths is not None:
        candidates = [
            fallback_paths["tracks_corrected_csv"],
            fallback_paths["tracks_interpolated_csv"],
            fallback_paths["tracks_raw_csv"],
            paths["tracks_corrected_csv"],
            paths["tracks_interpolated_csv"],
            paths["tracks_raw_csv"],
        ]
    else:
        candidates = [paths["tracks_corrected_csv"], paths["tracks_interpolated_csv"], paths["tracks_raw_csv"]]
    selected = first_existing(candidates)
    if selected is None:
        raise AppError(
            "SAMなし通常トラッキングCSVが見つかりません。\n"
            f"確認した場所: {', '.join(str(path) for path in candidates)}\n"
            "先に run_tracker.py を実行してください。"
        )
    return selected


def choose_sam_track_csv(paths: dict[str, Path], fallback_paths: dict[str, Path] | None, explicit: Path | None) -> Path:
    if explicit:
        if not explicit.exists():
            raise AppError(f"指定されたSAM補助ありCSVが見つかりません: {explicit}")
        return explicit
    candidates = [paths["cache_dir"] / filename for filename in SAM_TRACK_FILENAMES]
    if fallback_paths is not None:
        candidates.extend([fallback_paths["cache_dir"] / filename for filename in SAM_TRACK_FILENAMES])
    selected = first_existing(candidates)
    if selected is None:
        raise AppError(
            "SAM補助あり結果CSVが見つかりません。\n"
            f"確認した場所: {', '.join(str(path) for path in candidates)}\n"
            "SAMあり/なし比較には、SAM補助後の追跡CSVが必要です。\n"
            "例: cache/tracks_sam_assisted.csv を作成するか、--sam-track-csv で指定してください。"
        )
    return selected


def choose_sam_features_csv(paths: dict[str, Path], fallback_paths: dict[str, Path] | None, explicit: Path | None) -> Path | None:
    if explicit:
        if not explicit.exists():
            raise AppError(f"指定されたSAM特徴CSVが見つかりません: {explicit}")
        return explicit
    candidates = [paths["cache_dir"] / "sam_mask_features.csv"]
    if fallback_paths is not None:
        candidates.append(fallback_paths["cache_dir"] / "sam_mask_features.csv")
    return first_existing(candidates)


def load_sam_features(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise AppError(f"SAM特徴CSVを読み込めませんでした: {path}") from exc
    if df.empty or "frame_index" not in df:
        return None
    return df


def infer_processing_time(df: pd.DataFrame) -> float | None:
    return numeric_max(df, ["processing_time_sec", "elapsed_sec", "sam_processing_time_sec"])


def summarize_track(name: str, path: Path, df: pd.DataFrame, sam_features: pd.DataFrame | None = None) -> dict[str, Any]:
    lost = as_bool_series(df.get("lost_flag"), df.index)
    total_frames = int(len(df))
    interpolated = as_bool_series(df.get("interpolated_flag"), df.index)
    sam_used = as_bool_series(df.get("sam_used"), df.index)
    if "mask_available" in df:
        sam_used = sam_used | as_bool_series(df.get("mask_available"), df.index)
    if sam_features is not None and "frame_index" in sam_features:
        feature_frames = set(pd.to_numeric(sam_features["frame_index"], errors="coerce").dropna().astype(int).tolist())
        frame_values = pd.to_numeric(df["frame_index"], errors="coerce")
        sam_used = sam_used | frame_values.astype("Int64").isin(feature_frames).fillna(False)

    processing_time = infer_processing_time(df)
    if processing_time is None and sam_features is not None:
        processing_time = infer_processing_time(sam_features)
    fps_processed = float(total_frames / processing_time) if processing_time and processing_time > 0 else None
    masked_similarity = numeric_mean(df, ["average_masked_color_similarity", "masked_color_similarity", "mask_color_similarity", "sam_masked_color_similarity"])
    if masked_similarity is None and sam_features is not None:
        masked_similarity = numeric_mean(sam_features, ["average_masked_color_similarity", "masked_color_similarity", "mask_color_similarity", "sam_masked_color_similarity"])
    mask_quality = numeric_mean(df, ["mask_quality_score", "average_mask_quality_score"])
    if mask_quality is None and sam_features is not None:
        mask_quality = numeric_mean(sam_features, ["mask_quality_score", "average_mask_quality_score"])
    mask_ratio = numeric_mean(df, ["mask_person_ratio", "average_mask_person_ratio"])
    if mask_ratio is None and sam_features is not None:
        mask_ratio = numeric_mean(sam_features, ["mask_person_ratio", "average_mask_person_ratio"])
    sam_detection_count = int(as_bool_series(df.get("sam_used"), df.index).sum())
    if sam_features is not None and "mask_available" in sam_features:
        sam_detection_count = max(sam_detection_count, int(as_bool_series(sam_features.get("mask_available"), sam_features.index).sum()))

    return {
        "name": name,
        "path": str(path),
        "total_frames": total_frames,
        "tracking_success_rate": float((~lost).sum() / total_frames if total_frames else 0.0),
        "lost_frame_count": int(lost.sum()),
        "lost_ratio": float(lost.sum() / total_frames if total_frames else 0.0),
        "interpolated_frame_count": int(interpolated.sum()),
        "average_target_score": numeric_mean(df, ["target_score"]),
        "average_color_similarity": numeric_mean(df, ["color_similarity"]),
        "average_masked_color_similarity": masked_similarity,
        "average_mask_quality_score": mask_quality,
        "average_mask_person_ratio": mask_ratio,
        "processing_time_sec": processing_time,
        "fps_processed": fps_processed,
        "sam_used_frame_count": int(sam_used.sum()),
        "sam_used_detection_count": sam_detection_count,
        "sam_score_mode": first_text_value(df, ["sam_score_mode"]),
        "sam_weight": first_numeric_value(df, ["sam_weight"]),
        "sam_min_person_ratio": first_numeric_value(df, ["sam_min_person_ratio"]),
        "sam_min_mask_quality": first_numeric_value(df, ["sam_min_mask_quality"]),
        "sam_effect_enabled": bool(as_bool_series(df.get("sam_effect_enabled"), df.index).any()),
        "target_profile_source": first_text_value(df, ["target_profile_source"]),
    }


def compare_metric(metric: str, baseline: dict[str, Any], sam: dict[str, Any]) -> dict[str, Any]:
    base_value = baseline.get(metric)
    sam_value = sam.get(metric)
    if base_value is None or sam_value is None:
        return {
            "baseline": base_value,
            "sam": sam_value,
            "delta": None,
            "improvement_rate_pct": None,
            "worsening_rate_pct": None,
        }
    base_float = float(base_value)
    sam_float = float(sam_value)
    delta = sam_float - base_float
    signed_improvement = -delta if metric in LOWER_IS_BETTER else delta
    denominator = abs(base_float) if abs(base_float) > 1e-9 else 1.0
    rate = (signed_improvement / denominator) * 100.0
    return {
        "baseline": base_float,
        "sam": sam_float,
        "delta": float(delta),
        "improvement_rate_pct": float(max(rate, 0.0)),
        "worsening_rate_pct": float(max(-rate, 0.0)),
    }


def comparison_summary(baseline: dict[str, Any], sam: dict[str, Any]) -> dict[str, Any]:
    metrics = [
        "tracking_success_rate",
        "lost_frame_count",
        "lost_ratio",
        "interpolated_frame_count",
        "average_target_score",
        "average_color_similarity",
        "average_masked_color_similarity",
        "average_mask_quality_score",
        "average_mask_person_ratio",
        "processing_time_sec",
        "fps_processed",
        "sam_used_frame_count",
        "sam_used_detection_count",
    ]
    deltas = {metric: compare_metric(metric, baseline, sam) for metric in metrics}
    valid_rates = [value["improvement_rate_pct"] for value in deltas.values() if value["improvement_rate_pct"] is not None]
    valid_worse = [value["worsening_rate_pct"] for value in deltas.values() if value["worsening_rate_pct"] is not None]
    sam_score_mode = sam.get("sam_score_mode")
    warnings = sam_degradation_warnings(deltas, sam_score_mode)
    baseline_profile = baseline.get("target_profile_source")
    sam_profile = sam.get("target_profile_source")
    if baseline_profile and sam_profile and baseline_profile != sam_profile:
        warnings.append(
            "baselineとSAM runでtarget_profile_sourceが異なります。比較条件を揃えるため、同じ --target-profile を指定してください。"
        )
    recommendations = sam_recommendations(warnings)
    return {
        "metrics": deltas,
        "sam_score_mode": sam_score_mode,
        "sam_weight": sam.get("sam_weight"),
        "sam_min_person_ratio": sam.get("sam_min_person_ratio"),
        "sam_min_mask_quality": sam.get("sam_min_mask_quality"),
        "sam_effect_enabled": sam.get("sam_effect_enabled"),
        "baseline_target_profile_source": baseline_profile,
        "sam_target_profile_source": sam_profile,
        "average_improvement_rate_pct": float(np.mean(valid_rates)) if valid_rates else None,
        "average_worsening_rate_pct": float(np.mean(valid_worse)) if valid_worse else None,
        "sam_degradation_warning": bool(warnings),
        "warnings": warnings,
        "recommendations": recommendations,
    }


def sam_degradation_warnings(deltas: dict[str, dict[str, Any]], sam_score_mode: str | None = None) -> list[str]:
    warnings: list[str] = []
    success = deltas.get("tracking_success_rate", {})
    lost = deltas.get("lost_frame_count", {})
    lost_ratio = deltas.get("lost_ratio", {})
    if success.get("delta") is not None and float(success["delta"]) < -0.005:
        if sam_score_mode == "off":
            warnings.append(
                "sam_score_mode=off なのにtracking_success_rateが低下しています。SAM以外の設定差、入力CSVの対応、または実行条件の違いを確認してください。"
            )
        else:
            warnings.append(
                "SAMありrunでtracking_success_rateが低下しています。--sam-score-mode off に戻すか、--sam-weightを下げ、--sam-min-person-ratioを上げてください。"
            )
    if lost.get("delta") is not None and float(lost["delta"]) > 0:
        warnings.append(
            "SAMありrunでlost_frame_countが増えています。SAM特徴が強すぎる可能性があります。まず --sam-score-mode off に戻してください。"
        )
    if lost_ratio.get("delta") is not None and float(lost_ratio["delta"]) > 0.01:
        warnings.append(
            "SAMありrunでlost_ratioが悪化しています。mask_person_ratioが低い候補を使わないよう --sam-min-person-ratio を上げてください。"
        )
    return warnings


def sam_recommendations(warnings: list[str]) -> list[str]:
    if not warnings:
        return []
    return [
        "--sam-score-mode off でSAMを診断専用に戻す",
        "--sam-weight 0.05 から再検証する",
        "--sam-min-person-ratio を 0.50 以上へ上げる",
        "--sam-only-low-confidence を試し、低confidence候補だけSAMを使う",
    ]


def axis_values(df: pd.DataFrame) -> pd.Series:
    if "time_sec" in df:
        values = pd.to_numeric(df["time_sec"], errors="coerce")
        if values.notna().any():
            return values
    return pd.to_numeric(df["frame_index"], errors="coerce")


def plot_sam_comparison(
    baseline_df: pd.DataFrame,
    sam_df: pd.DataFrame,
    sam_features: pd.DataFrame | None,
    output_path: Path,
) -> None:
    ensure_parent_dir(output_path)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, constrained_layout=True)
    ax_score, ax_events, ax_similarity = axes
    ax_score.set_title("Target score trend")
    ax_score.set_ylabel("target_score")
    ax_events.set_title("Lost / interpolated / SAM usage")
    ax_events.set_ylabel("event")
    ax_similarity.set_title("Color similarity trend")
    ax_similarity.set_ylabel("similarity")
    ax_similarity.set_xlabel("time [sec] or frame")

    for label, df, color in [("baseline", baseline_df, "#2f81f7"), ("sam", sam_df, "#f97316")]:
        x = axis_values(df)
        if "target_score" in df:
            ax_score.plot(x, pd.to_numeric(df["target_score"], errors="coerce"), label=label, color=color, linewidth=1.4)
        if "color_similarity" in df:
            ax_similarity.plot(x, pd.to_numeric(df["color_similarity"], errors="coerce"), label=f"{label} color", color=color, linewidth=1.2)
        for column, linestyle in [
            ("masked_color_similarity", "--"),
            ("mask_color_similarity", "--"),
            ("sam_masked_color_similarity", "--"),
        ]:
            if column in df:
                ax_similarity.plot(x, pd.to_numeric(df[column], errors="coerce"), label=f"{label} masked", color=color, linestyle=linestyle, linewidth=1.2)
                break

    sam_used = as_bool_series(sam_df.get("sam_used"), sam_df.index)
    if "mask_available" in sam_df:
        sam_used = sam_used | as_bool_series(sam_df.get("mask_available"), sam_df.index)
    if sam_features is not None and "frame_index" in sam_features:
        feature_frames = set(pd.to_numeric(sam_features["frame_index"], errors="coerce").dropna().astype(int).tolist())
        sam_used = sam_used | pd.to_numeric(sam_df["frame_index"], errors="coerce").astype("Int64").isin(feature_frames).fillna(False)

    x_sam = axis_values(sam_df)
    baseline_lost = as_bool_series(baseline_df.get("lost_flag"), baseline_df.index)
    sam_lost = as_bool_series(sam_df.get("lost_flag"), sam_df.index)
    sam_interpolated = as_bool_series(sam_df.get("interpolated_flag"), sam_df.index)
    ax_events.scatter(axis_values(baseline_df)[baseline_lost], np.full(int(baseline_lost.sum()), 3), color="#f85149", s=18, label="baseline lost")
    ax_events.scatter(x_sam[sam_lost], np.full(int(sam_lost.sum()), 2), color="#d29922", s=18, label="sam lost")
    ax_events.scatter(x_sam[sam_interpolated], np.full(int(sam_interpolated.sum()), 1), color="#a371f7", s=18, label="interpolated")
    ax_events.scatter(x_sam[sam_used], np.full(int(sam_used.sum()), 0), color="#2ea043", s=18, label="SAM used")
    ax_events.set_yticks([0, 1, 2, 3])
    ax_events.set_yticklabels(["SAM used", "interpolated", "sam lost", "baseline lost"])

    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def compare_project(
    project_ref: str | Path,
    run_name: str | None,
    baseline_csv: str | None,
    sam_track_csv: str | None,
    sam_features_csv: str | None,
) -> tuple[Path, Path, dict[str, Any]]:
    project, project_dir = load_project(project_ref)
    paths = ensure_project_dirs(project_dir, run_name=run_name) if run_name else get_project_paths(project_dir)
    root_paths = get_project_paths(project_dir)
    fallback_paths = root_paths if run_name else None
    baseline_path = choose_baseline_csv(paths, fallback_paths, resolve_input_path(project_dir, baseline_csv))
    sam_path = choose_sam_track_csv(paths, fallback_paths, resolve_input_path(project_dir, sam_track_csv))
    features_path = choose_sam_features_csv(paths, fallback_paths, resolve_input_path(project_dir, sam_features_csv))

    baseline_df = load_track_csv(baseline_path, "SAMなし通常トラッキングCSV")
    sam_df = load_track_csv(sam_path, "SAM補助ありトラッキングCSV")
    sam_features = load_sam_features(features_path)

    baseline_summary = summarize_track("baseline", baseline_path, baseline_df)
    sam_summary = summarize_track("sam_assisted", sam_path, sam_df, sam_features)
    summary = comparison_summary(baseline_summary, sam_summary)

    output_png = paths["outputs_dir"] / "sam_comparison.png"
    output_json = paths["outputs_dir"] / "sam_comparison_report.json"
    plot_sam_comparison(baseline_df, sam_df, sam_features, output_png)
    report = {
        "project": str(project_dir),
        "run_name": run_name,
        "created_at": utc_now_iso(),
        "baseline": baseline_summary,
        "sam_assisted": sam_summary,
        "sam_features_csv": str(features_path) if features_path else None,
        "summary": summary,
        "outputs": {
            "sam_comparison_png": str(output_png),
            "sam_comparison_report_json": str(output_json),
        },
    }
    save_json(output_json, report)

    output_paths = {
        "sam_comparison_png": path_for_project_json(project_dir, output_png),
        "sam_comparison_report_json": path_for_project_json(project_dir, output_json),
    }
    if run_name:
        update_project_run(project, run_name, {"output_paths": output_paths, "sam_comparison": report})
    else:
        project["output_paths"] = project.get("output_paths", {})
        project["output_paths"].update(output_paths)
        project["sam_comparison"] = report
    save_project(project_dir, project)
    return output_png, output_json, report


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        image_path, report_path, report = compare_project(
            args.project,
            args.run_name,
            args.baseline_csv,
            args.sam_track_csv,
            args.sam_features_csv,
        )
        print_info(f"SAM比較画像: {image_path}")
        print_info(f"SAM比較レポート: {report_path}")
        success_delta = report.get("summary", {}).get("metrics", {}).get("tracking_success_rate", {}).get("delta")
        lost_delta = report.get("summary", {}).get("metrics", {}).get("lost_frame_count", {}).get("delta")
        print_info(f"tracking_success_rate差分: {success_delta}")
        print_info(f"lost_frame_count差分: {lost_delta}")
        for warning in report.get("summary", {}).get("warnings", []):
            print_info(f"SAM警告: {warning}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("ユーザー操作により中断しました。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
