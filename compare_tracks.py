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
from src.utils import (
    AppError,
    configure_utf8_stdio,
    ensure_parent_dir,
    load_json,
    print_error,
    print_info,
    save_json,
    transform_points_homography,
)


TRACK_ORDER = ["raw", "interpolated", "corrected"]
TRACK_COLORS = {
    "raw": "#2f81f7",
    "interpolated": "#f97316",
    "corrected": "#2ea043",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="raw / interpolated / corrected の追跡結果を比較してレポートを作成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="project/runs/<run-name>/ のtracksを優先し、結果もrun配下へ保存")
    parser.add_argument("--smoothing-window", type=int, default=5, help="速度比較に使う平滑化窓")
    parser.add_argument("--max-speed-km-h", type=float, default=40.0, help="異常速度判定しきい値")
    return parser


def as_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    text = series.fillna(False).astype(str).str.strip().str.lower()
    return text.isin(["true", "1", "1.0", "yes", "y"])


def load_track(path: Path, label: str) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise AppError(f"{label} を読み込めませんでした: {path}") from exc
    if df.empty:
        return None
    if "lost_flag" not in df:
        raise AppError(f"{label} に lost_flag 列がありません: {path}")
    return df


def load_homography(paths: dict[str, Path], fallback_paths: dict[str, Path] | None = None) -> list[list[float]] | None:
    pitch_path = paths["pitch_config_json"]
    if not pitch_path.exists() and fallback_paths is not None:
        pitch_path = fallback_paths["pitch_config_json"]
    if not pitch_path.exists():
        return None
    config = load_json(pitch_path)
    return config.get("homography_matrix")


def add_pitch_and_speed(
    df: pd.DataFrame,
    homography: list[list[float]] | None,
    smoothing_window: int,
    max_speed_km_h: float,
) -> pd.DataFrame:
    out = df.copy()
    out["lost_flag"] = as_bool_series(out["lost_flag"])
    valid = (~out["lost_flag"]) & out["foot_x"].notna() & out["foot_y"].notna()
    out["pitch_x_m"] = np.nan
    out["pitch_y_m"] = np.nan
    if homography is not None and valid.any():
        points = out.loc[valid, ["foot_x", "foot_y"]].to_numpy(dtype=np.float32)
        transformed = transform_points_homography(points, homography)
        out.loc[valid, "pitch_x_m"] = transformed[:, 0]
        out.loc[valid, "pitch_y_m"] = transformed[:, 1]

    window = max(1, int(smoothing_window))
    if homography is None:
        out["distance_from_prev_m"] = np.nan
        out["total_distance_m"] = np.nan
        out["speed_km_h"] = np.nan
        out["speed_outlier_flag"] = False
        return out

    smooth_x = out["pitch_x_m"].rolling(window=window, min_periods=1, center=True).median()
    smooth_y = out["pitch_y_m"].rolling(window=window, min_periods=1, center=True).median()
    time_sec = pd.to_numeric(out["time_sec"], errors="coerce") if "time_sec" in out else pd.Series(np.nan, index=out.index)
    dt = time_sec.diff()
    if dt.dropna().empty or float(dt.dropna().median()) <= 0:
        fps = float(pd.to_numeric(out.get("fps"), errors="coerce").dropna().iloc[0]) if "fps" in out and out["fps"].notna().any() else 30.0
        dt = pd.to_numeric(out["frame_index"], errors="coerce").diff() / fps
    dt = dt.fillna(0.0)
    prev_valid = valid.shift(1, fill_value=False)
    distance = np.sqrt(smooth_x.diff() ** 2 + smooth_y.diff() ** 2)
    distance = distance.where(valid & prev_valid & (dt > 0), 0.0).fillna(0.0)
    speed_km_h = ((distance / dt.replace(0, np.nan)) * 3.6).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    speed_outlier = (speed_km_h >= max_speed_km_h) & valid & prev_valid
    speed_km_h = speed_km_h.mask(speed_outlier).interpolate(method="linear", limit_direction="both").fillna(0.0)
    speed_km_h = speed_km_h.rolling(window=window, min_periods=1, center=True).median()
    distance = (speed_km_h / 3.6) * dt
    distance = distance.where(valid & prev_valid & (dt > 0), 0.0).fillna(0.0)
    out["distance_from_prev_m"] = distance
    out["total_distance_m"] = distance.cumsum()
    out["speed_km_h"] = speed_km_h.fillna(0.0)
    out["speed_outlier_flag"] = speed_outlier.fillna(False)
    return out


def max_jump_distance(df: pd.DataFrame, homography_available: bool) -> float | None:
    valid = (~as_bool_series(df["lost_flag"])) & df["foot_x"].notna() & df["foot_y"].notna()
    if int(valid.sum()) < 2:
        return 0.0
    if homography_available and {"pitch_x_m", "pitch_y_m"}.issubset(df.columns):
        coords = df.loc[valid, ["pitch_x_m", "pitch_y_m"]].to_numpy(dtype=float)
    else:
        coords = df.loc[valid, ["foot_x", "foot_y"]].to_numpy(dtype=float)
    if len(coords) < 2:
        return 0.0
    jumps = np.sqrt(np.sum(np.diff(coords, axis=0) ** 2, axis=1))
    return float(np.nanmax(jumps)) if len(jumps) else 0.0


def summarize_track(
    name: str,
    path: Path,
    df: pd.DataFrame,
    homography_available: bool,
) -> dict[str, Any]:
    lost = as_bool_series(df["lost_flag"])
    valid = ~lost
    total_frames = int(len(df))
    interpolated_count = int(as_bool_series(df.get("interpolated_flag", pd.Series(False, index=df.index))).sum())
    total_distance_value = None
    max_speed_value = None
    average_speed_value = None
    if homography_available and "total_distance_m" in df and df["total_distance_m"].notna().any():
        total_distance_value = float(df["total_distance_m"].dropna().iloc[-1])
        max_speed_value = float(df["speed_km_h"].max()) if "speed_km_h" in df else None
        average_speed_value = float(df.loc[valid, "speed_km_h"].mean()) if "speed_km_h" in df and valid.any() else 0.0
    return {
        "name": name,
        "path": str(path),
        "total_frames": total_frames,
        "lost_frame_count": int(lost.sum()),
        "tracking_success_rate": float(valid.sum() / total_frames if total_frames else 0.0),
        "total_distance_m": total_distance_value,
        "max_speed_km_h": max_speed_value,
        "average_speed_km_h": average_speed_value,
        "interpolated_frame_count": interpolated_count,
        "speed_outlier_count": int(as_bool_series(df.get("speed_outlier_flag", pd.Series(False, index=df.index))).sum()),
        "max_jump_distance": max_jump_distance(df, homography_available),
        "max_jump_unit": "m" if homography_available else "px",
    }


def load_available_tracks(
    paths: dict[str, Path],
    fallback_paths: dict[str, Path] | None = None,
) -> dict[str, tuple[Path, pd.DataFrame]]:
    candidates = {
        "raw": [paths["tracks_raw_csv"]],
        "interpolated": [paths["tracks_interpolated_csv"]],
        "corrected": [paths["tracks_corrected_csv"]],
    }
    if fallback_paths is not None:
        candidates["raw"].append(fallback_paths["tracks_raw_csv"])
        candidates["interpolated"].append(fallback_paths["tracks_interpolated_csv"])
        candidates["corrected"].append(fallback_paths["tracks_corrected_csv"])
    tracks: dict[str, tuple[Path, pd.DataFrame]] = {}
    for name, candidate_paths in candidates.items():
        for path in candidate_paths:
            df = load_track(path, name)
            if df is not None:
                tracks[name] = (path, df)
                break
    if "raw" not in tracks:
        raise AppError(f"比較には tracks_raw.csv が必要です: {paths['tracks_raw_csv']}")
    return tracks


def save_comparison_plot(
    processed_tracks: dict[str, pd.DataFrame],
    output_path: Path,
    homography_available: bool,
) -> None:
    ensure_parent_dir(output_path)
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), constrained_layout=True)
    ax_traj, ax_speed = axes
    ax_traj.set_title("Track comparison")
    ax_traj.set_xlabel("pitch x [m]" if homography_available else "image x [px]")
    ax_traj.set_ylabel("pitch y [m]" if homography_available else "image y [px]")
    ax_speed.set_title("Speed comparison")
    ax_speed.set_xlabel("time [sec]")
    ax_speed.set_ylabel("speed [km/h]")

    for name in TRACK_ORDER:
        if name not in processed_tracks:
            continue
        df = processed_tracks[name]
        lost = as_bool_series(df["lost_flag"])
        valid = (~lost) & df["foot_x"].notna() & df["foot_y"].notna()
        color = TRACK_COLORS[name]
        if homography_available and {"pitch_x_m", "pitch_y_m"}.issubset(df.columns):
            x_col, y_col = "pitch_x_m", "pitch_y_m"
            valid = valid & df[x_col].notna() & df[y_col].notna()
        else:
            x_col, y_col = "foot_x", "foot_y"
        if valid.any():
            ax_traj.plot(df.loc[valid, x_col], df.loc[valid, y_col], color=color, linewidth=1.6, label=f"{name} trajectory")
        if name == "raw" and lost.any():
            lost_rows = df.loc[lost]
            if {"bbox_center_x", "bbox_center_y"}.issubset(df.columns):
                ax_traj.scatter(lost_rows["bbox_center_x"], lost_rows["bbox_center_y"], s=16, color="#f85149", alpha=0.45, label="raw lost")
        if name == "interpolated" and "interpolated_flag" in df:
            interp = as_bool_series(df["interpolated_flag"]) & valid
            if interp.any():
                ax_traj.scatter(df.loc[interp, x_col], df.loc[interp, y_col], s=34, color="#f97316", edgecolors="black", linewidths=0.4, label="interpolated points")
        if "speed_km_h" in df and df["speed_km_h"].notna().any():
            time = (
                pd.to_numeric(df["time_sec"], errors="coerce")
                if "time_sec" in df
                else pd.to_numeric(df["frame_index"], errors="coerce")
            )
            ax_speed.plot(time, df["speed_km_h"], color=color, linewidth=1.4, label=name)

    raw = processed_tracks.get("raw")
    if raw is not None:
        lost = as_bool_series(raw["lost_flag"])
        if lost.any() and "frame_index" in raw:
            for start, end in lost_spans(raw):
                ax_speed.axvspan(start, end, color="#f85149", alpha=0.10)

    ax_traj.grid(True, alpha=0.25)
    ax_speed.grid(True, alpha=0.25)
    ax_traj.legend(loc="best")
    ax_speed.legend(loc="best")
    if not homography_available:
        ax_traj.invert_yaxis()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def lost_spans(df: pd.DataFrame) -> list[tuple[float, float]]:
    lost = as_bool_series(df["lost_flag"]).tolist()
    axis_values = (
        pd.to_numeric(df["time_sec"], errors="coerce")
        if "time_sec" in df
        else pd.to_numeric(df["frame_index"], errors="coerce")
    )
    frames = axis_values.fillna(0).tolist()
    spans: list[tuple[float, float]] = []
    start = None
    for index, is_lost in enumerate(lost):
        if is_lost and start is None:
            start = frames[index]
        if start is not None and (not is_lost or index == len(lost) - 1):
            end = frames[index - 1] if not is_lost else frames[index]
            spans.append((float(start), float(end)))
            start = None
    return spans


def compare_project(
    project_ref: str | Path,
    smoothing_window: int,
    max_speed_km_h: float,
    run_name: str | None = None,
) -> tuple[Path, Path, dict]:
    project, project_dir = load_project(project_ref)
    paths = ensure_project_dirs(project_dir, run_name=run_name) if run_name else get_project_paths(project_dir)
    root_paths = get_project_paths(project_dir)
    tracks = load_available_tracks(paths, root_paths if run_name else None)
    homography = load_homography(paths, root_paths if run_name else None)
    homography_available = homography is not None

    processed_tracks: dict[str, pd.DataFrame] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for name, (path, df) in tracks.items():
        processed = add_pitch_and_speed(df, homography, smoothing_window, max_speed_km_h)
        processed_tracks[name] = processed
        summaries[name] = summarize_track(name, path, processed, homography_available)

    raw_summary = summaries.get("raw", {})
    interp_summary = summaries.get("interpolated", {})
    corrected_summary = summaries.get("corrected", {})
    improvements = {
        "lost_reduction_interpolated": None,
        "success_rate_delta_interpolated": None,
        "lost_reduction_corrected": None,
        "success_rate_delta_corrected": None,
    }
    if interp_summary:
        improvements["lost_reduction_interpolated"] = int(raw_summary.get("lost_frame_count", 0) - interp_summary.get("lost_frame_count", 0))
        improvements["success_rate_delta_interpolated"] = float(
            interp_summary.get("tracking_success_rate", 0.0) - raw_summary.get("tracking_success_rate", 0.0)
        )
    if corrected_summary:
        improvements["lost_reduction_corrected"] = int(raw_summary.get("lost_frame_count", 0) - corrected_summary.get("lost_frame_count", 0))
        improvements["success_rate_delta_corrected"] = float(
            corrected_summary.get("tracking_success_rate", 0.0) - raw_summary.get("tracking_success_rate", 0.0)
        )

    report = {
        "project": str(project_dir),
        "run_name": run_name,
        "created_at": utc_now_iso(),
        "homography_available": homography_available,
        "distance_unit": "m" if homography_available else "px",
        "speed_metrics_available": homography_available,
        "smoothing_window": int(smoothing_window),
        "max_speed_km_h": float(max_speed_km_h),
        "tracks": summaries,
        "improvements": improvements,
    }

    save_comparison_plot(processed_tracks, paths["track_comparison_png"], homography_available)
    save_json(paths["track_comparison_report_json"], report)

    output_paths = {
        "track_comparison_png": path_for_project_json(project_dir, paths["track_comparison_png"]),
        "track_comparison_report_json": path_for_project_json(project_dir, paths["track_comparison_report_json"]),
    }
    if run_name:
        update_project_run(
            project,
            run_name,
            {
                "run_dir": path_for_project_json(project_dir, paths["run_dir"]),
                "output_paths": output_paths,
                "comparison": report,
            },
        )
    else:
        project["output_paths"] = project.get("output_paths", {})
        project["output_paths"].update(output_paths)
        project["comparison"] = report
    save_project(project_dir, project)
    return paths["track_comparison_png"], paths["track_comparison_report_json"], report


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        image_path, report_path, report = compare_project(
            args.project,
            args.smoothing_window,
            args.max_speed_km_h,
            args.run_name,
        )
        print_info(f"比較画像: {image_path}")
        print_info(f"比較レポート: {report_path}")
        raw_lost = report.get("tracks", {}).get("raw", {}).get("lost_frame_count")
        interpolated_lost = report.get("tracks", {}).get("interpolated", {}).get("lost_frame_count")
        print_info(f"lost frames raw/interpolated: {raw_lost} / {interpolated_lost}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("ユーザー操作により中断しました。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
