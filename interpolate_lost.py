from __future__ import annotations

import argparse
import json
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
from src.utils import AppError, configure_utf8_stdio, ensure_dir, ensure_parent_dir, print_error, print_info, save_json


INTERPOLATE_COLUMNS = [
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "bbox_center_x",
    "bbox_center_y",
    "foot_x",
    "foot_y",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="lost_flag=true の区間を前後フレームと all_tracks.csv から後処理補間する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="project/runs/<run-name>/ のtracksを優先し、結果もrun配下へ保存")
    parser.add_argument("--max-gap-frames", type=int, default=15, help="線形補間する最大lost長")
    parser.add_argument("--smooth-window", type=int, default=5, help="補間後のfoot_x/foot_y平滑化窓")
    return parser


def as_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def load_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise AppError(f"{label} が見つかりません: {path}")
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise AppError(f"{label} を読み込めませんでした: {path}") from exc


def detect_lost_segments(df: pd.DataFrame) -> list[dict[str, Any]]:
    lost = as_bool_series(df["lost_flag"])
    segments: list[dict[str, Any]] = []
    start_index: int | None = None
    for index, is_lost in enumerate(lost.tolist()):
        if is_lost and start_index is None:
            start_index = index
        if start_index is not None and (not is_lost or index == len(lost) - 1):
            end_index = index - 1 if not is_lost else index
            before_index = start_index - 1 if start_index > 0 else None
            after_index = end_index + 1 if end_index + 1 < len(df) else None
            segments.append(
                {
                    "start_index": start_index,
                    "end_index": end_index,
                    "start_frame": int(df.iloc[start_index]["frame_index"]),
                    "end_frame": int(df.iloc[end_index]["frame_index"]),
                    "length": int(end_index - start_index + 1),
                    "before_index": before_index,
                    "after_index": after_index,
                    "before_frame": int(df.iloc[before_index]["frame_index"]) if before_index is not None else None,
                    "after_frame": int(df.iloc[after_index]["frame_index"]) if after_index is not None else None,
                    "method": "unprocessed",
                    "confidence": 0.0,
                }
            )
            start_index = None
    return segments


def is_valid_anchor(row: pd.Series) -> bool:
    return (
        not bool(row.get("lost_flag", False))
        and pd.notna(row.get("foot_x"))
        and pd.notna(row.get("foot_y"))
        and pd.notna(row.get("bbox_x1"))
        and pd.notna(row.get("bbox_y1"))
        and pd.notna(row.get("bbox_x2"))
        and pd.notna(row.get("bbox_y2"))
    )


def linear_prediction(before: pd.Series, after: pd.Series, frame_index: int) -> dict[str, float]:
    before_frame = float(before["frame_index"])
    after_frame = float(after["frame_index"])
    span = max(1.0, after_frame - before_frame)
    ratio = (float(frame_index) - before_frame) / span
    prediction: dict[str, float] = {}
    for column in INTERPOLATE_COLUMNS:
        prediction[column] = float(before[column]) + (float(after[column]) - float(before[column])) * ratio
    return prediction


def candidate_bbox(candidate: pd.Series) -> tuple[float, float, float, float] | None:
    for column in ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]:
        if column not in candidate or pd.isna(candidate[column]):
            break
    else:
        return (
            float(candidate["bbox_x1"]),
            float(candidate["bbox_y1"]),
            float(candidate["bbox_x2"]),
            float(candidate["bbox_y2"]),
        )
    if "bbox" not in candidate or pd.isna(candidate["bbox"]):
        return None
    try:
        values = json.loads(str(candidate["bbox"]))
        if len(values) == 4:
            return tuple(float(v) for v in values)
    except Exception:
        return None
    return None


def bbox_size_score(prediction: dict[str, float], bbox: tuple[float, float, float, float]) -> float:
    pred_w = max(1.0, prediction["bbox_x2"] - prediction["bbox_x1"])
    pred_h = max(1.0, prediction["bbox_y2"] - prediction["bbox_y1"])
    x1, y1, x2, y2 = bbox
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    width_score = 1.0 - min(abs(width - pred_w) / max(width, pred_w), 1.0)
    height_score = 1.0 - min(abs(height - pred_h) / max(height, pred_h), 1.0)
    return float((width_score + height_score) / 2.0)


def parse_color_score(candidate: pd.Series) -> float:
    if "color_similarity" in candidate and pd.notna(candidate["color_similarity"]):
        return float(candidate["color_similarity"])
    if "target_score" in candidate and pd.notna(candidate["target_score"]):
        return float(candidate["target_score"])
    if "color_features" in candidate and pd.notna(candidate["color_features"]):
        try:
            features = json.loads(str(candidate["color_features"]))
            if features.get("color_similarity") is not None:
                return float(features["color_similarity"])
        except Exception:
            return 0.0
    return 0.0


def choose_candidate(
    candidates: pd.DataFrame,
    prediction: dict[str, float],
    target_team: str,
) -> tuple[pd.Series | None, float]:
    if candidates.empty:
        return None, 0.0
    pred_foot = np.array([prediction["foot_x"], prediction["foot_y"]], dtype=float)
    pred_height = max(10.0, prediction["bbox_y2"] - prediction["bbox_y1"])
    max_distance = max(35.0, pred_height * 1.8)
    best_candidate = None
    best_score = 0.0
    for _index, candidate in candidates.iterrows():
        bbox = candidate_bbox(candidate)
        if bbox is None or pd.isna(candidate.get("foot_x")) or pd.isna(candidate.get("foot_y")):
            continue
        role_label = str(candidate.get("role_label") or "unknown")
        team_label = str(candidate.get("team_label") or "unknown")
        if role_label == "referee":
            continue
        foot = np.array([float(candidate["foot_x"]), float(candidate["foot_y"])], dtype=float)
        distance = float(np.linalg.norm(foot - pred_foot))
        distance_score = max(0.0, 1.0 - distance / max_distance)
        team_score = 1.0 if team_label == target_team else (0.45 if team_label == "unknown" else 0.0)
        if team_score <= 0.0:
            continue
        size_score = bbox_size_score(prediction, bbox)
        color_score = parse_color_score(candidate)
        tracker_score = float(candidate.get("target_score") or 0.0)
        score = (
            distance_score * 0.45
            + team_score * 0.25
            + size_score * 0.15
            + max(color_score, tracker_score) * 0.15
        )
        if score > best_score:
            best_score = float(score)
            best_candidate = candidate
    if best_candidate is not None and best_score >= 0.58:
        return best_candidate, best_score
    return None, best_score


def apply_prediction_to_row(
    df: pd.DataFrame,
    row_index: int,
    prediction: dict[str, float],
    method: str,
    confidence: float,
    source_track_id: int | None,
) -> None:
    for column, value in prediction.items():
        df.at[row_index, column] = value
    df.at[row_index, "bbox_center_x"] = (float(df.at[row_index, "bbox_x1"]) + float(df.at[row_index, "bbox_x2"])) / 2.0
    df.at[row_index, "bbox_center_y"] = (float(df.at[row_index, "bbox_y1"]) + float(df.at[row_index, "bbox_y2"])) / 2.0
    df.at[row_index, "foot_x"] = (float(df.at[row_index, "bbox_x1"]) + float(df.at[row_index, "bbox_x2"])) / 2.0
    df.at[row_index, "foot_y"] = float(df.at[row_index, "bbox_y2"])
    df.at[row_index, "lost_flag"] = False
    df.at[row_index, "interpolated_flag"] = True
    df.at[row_index, "interpolation_method"] = method
    df.at[row_index, "interpolation_confidence"] = confidence
    df.at[row_index, "source_track_id"] = source_track_id
    if source_track_id is not None:
        df.at[row_index, "track_id"] = source_track_id


def candidate_to_prediction(candidate: pd.Series) -> dict[str, float]:
    bbox = candidate_bbox(candidate)
    if bbox is None:
        raise AppError("候補bboxを読み取れませんでした。")
    x1, y1, x2, y2 = bbox
    return {
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_x2": x2,
        "bbox_y2": y2,
        "bbox_center_x": (x1 + x2) / 2.0,
        "bbox_center_y": (y1 + y2) / 2.0,
        "foot_x": (x1 + x2) / 2.0,
        "foot_y": y2,
    }


def smooth_interpolated_rows(df: pd.DataFrame, smooth_window: int) -> None:
    window = max(1, int(smooth_window))
    if window <= 1 or "interpolated_flag" not in df:
        return
    valid = (~as_bool_series(df["lost_flag"])) & df["foot_x"].notna() & df["foot_y"].notna()
    smooth_x = df["foot_x"].where(valid).rolling(window=window, min_periods=1, center=True).mean()
    smooth_y = df["foot_y"].where(valid).rolling(window=window, min_periods=1, center=True).mean()
    rows = as_bool_series(df["interpolated_flag"]) & valid
    for index in df.index[rows]:
        old_x = float(df.at[index, "foot_x"])
        old_y = float(df.at[index, "foot_y"])
        if pd.isna(smooth_x.at[index]) or pd.isna(smooth_y.at[index]):
            continue
        dx = float(smooth_x.at[index]) - old_x
        dy = float(smooth_y.at[index]) - old_y
        for column in ["bbox_x1", "bbox_x2", "bbox_center_x", "foot_x"]:
            df.at[index, column] = float(df.at[index, column]) + dx
        for column in ["bbox_y1", "bbox_y2", "bbox_center_y", "foot_y"]:
            df.at[index, column] = float(df.at[index, column]) + dy


def save_interpolated_trajectory(df: pd.DataFrame, output_path: Path) -> None:
    ensure_parent_dir(output_path)
    valid = (~as_bool_series(df["lost_flag"])) & df["foot_x"].notna() & df["foot_y"].notna()
    interpolated = as_bool_series(df.get("interpolated_flag", pd.Series(False, index=df.index))) & valid
    original = valid & (~interpolated)
    width = int(pd.to_numeric(df.get("frame_width"), errors="coerce").dropna().iloc[0]) if "frame_width" in df and df["frame_width"].notna().any() else int(df["foot_x"].max() + 50)
    height = int(pd.to_numeric(df.get("frame_height"), errors="coerce").dropna().iloc[0]) if "frame_height" in df and df["frame_height"].notna().any() else int(df["foot_y"].max() + 50)
    plt.figure(figsize=(10, 6))
    plt.xlim(0, width)
    plt.ylim(height, 0)
    plt.xlabel("image x [px]")
    plt.ylabel("image y [px]")
    plt.title("Interpolated target trajectory")
    if valid.any():
        plt.plot(df.loc[valid, "foot_x"], df.loc[valid, "foot_y"], color="#8b949e", linewidth=1.4, alpha=0.75)
    if original.any():
        plt.scatter(df.loc[original, "foot_x"], df.loc[original, "foot_y"], s=14, color="#2f81f7", label="tracked")
    if interpolated.any():
        plt.scatter(df.loc[interpolated, "foot_x"], df.loc[interpolated, "foot_y"], s=28, color="#f97316", label="interpolated")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()


def save_segment_debug(
    segment: dict[str, Any],
    df: pd.DataFrame,
    all_tracks: pd.DataFrame,
    output_dir: Path,
) -> None:
    ensure_dir(output_dir)
    start_frame = int(segment["start_frame"])
    end_frame = int(segment["end_frame"])
    padding = max(5, int(segment["length"]))
    view = df[
        (pd.to_numeric(df["frame_index"], errors="coerce") >= start_frame - padding)
        & (pd.to_numeric(df["frame_index"], errors="coerce") <= end_frame + padding)
    ]
    candidates = all_tracks[
        (pd.to_numeric(all_tracks["frame_index"], errors="coerce") >= start_frame)
        & (pd.to_numeric(all_tracks["frame_index"], errors="coerce") <= end_frame)
    ]
    plt.figure(figsize=(8, 6))
    plt.title(f"lost {start_frame}-{end_frame} / {segment['method']}")
    if not view.empty:
        flags = as_bool_series(view.get("interpolated_flag", pd.Series(False, index=view.index)))
        plt.plot(view["foot_x"], view["foot_y"], color="#8b949e", linewidth=1.2)
        plt.scatter(view.loc[~flags, "foot_x"], view.loc[~flags, "foot_y"], s=20, label="tracked")
        plt.scatter(view.loc[flags, "foot_x"], view.loc[flags, "foot_y"], s=34, label="interpolated")
    if not candidates.empty and {"foot_x", "foot_y"}.issubset(candidates.columns):
        plt.scatter(candidates["foot_x"], candidates["foot_y"], s=10, alpha=0.35, label="all_tracks candidates")
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"lost_{start_frame:06d}_{end_frame:06d}.png", dpi=150)
    plt.close()


def prefer_existing(primary: Path, fallback: Path) -> Path:
    return primary if primary.exists() else fallback


def interpolate_project(
    project_ref: str | Path,
    max_gap_frames: int,
    smooth_window: int,
    run_name: str | None = None,
) -> tuple[Path, dict]:
    project, project_dir = load_project(project_ref)
    paths = ensure_project_dirs(project_dir, run_name=run_name) if run_name else get_project_paths(project_dir)
    root_paths = get_project_paths(project_dir)
    source_tracks_raw = prefer_existing(paths["tracks_raw_csv"], root_paths["tracks_raw_csv"])
    source_all_tracks = prefer_existing(paths["all_tracks_csv"], root_paths["all_tracks_csv"])
    track_df = load_csv(source_tracks_raw, "tracks_raw.csv").copy()
    all_tracks = load_csv(source_all_tracks, "all_tracks.csv").copy()
    if "lost_flag" not in track_df:
        raise AppError("tracks_raw.csv に lost_flag 列がありません。")

    track_df["lost_flag"] = as_bool_series(track_df["lost_flag"])
    track_df["original_lost_flag"] = track_df["lost_flag"]
    track_df["interpolated_flag"] = False
    track_df["interpolation_method"] = ""
    track_df["interpolation_confidence"] = 0.0
    track_df["source_track_id"] = track_df.get("track_id")

    target_team = str(project.get("target_team") or project.get("target_player", {}).get("target_team") or "team_a")
    segments = detect_lost_segments(track_df)
    segment_logs: list[dict[str, Any]] = []

    for segment in segments:
        log_item = {key: value for key, value in segment.items() if not key.endswith("_index")}
        before_index = segment["before_index"]
        after_index = segment["after_index"]
        if segment["length"] > max_gap_frames:
            log_item.update({"method": "skipped_too_long", "confidence": 0.0})
            segment_logs.append(log_item)
            continue
        if before_index is None or after_index is None:
            log_item.update({"method": "skipped_no_anchor", "confidence": 0.0})
            segment_logs.append(log_item)
            continue
        before = track_df.iloc[before_index]
        after = track_df.iloc[after_index]
        if not is_valid_anchor(before) or not is_valid_anchor(after):
            log_item.update({"method": "skipped_invalid_anchor", "confidence": 0.0})
            segment_logs.append(log_item)
            continue

        methods: list[str] = []
        confidences: list[float] = []
        for row_index in range(segment["start_index"], segment["end_index"] + 1):
            frame_index = int(track_df.at[row_index, "frame_index"])
            prediction = linear_prediction(before, after, frame_index)
            frame_candidates = all_tracks[pd.to_numeric(all_tracks["frame_index"], errors="coerce") == frame_index]
            candidate, candidate_confidence = choose_candidate(frame_candidates, prediction, target_team)
            if candidate is not None:
                method = "all_tracks_candidate"
                confidence = candidate_confidence
                prediction = candidate_to_prediction(candidate)
                source_track_id = int(candidate["track_id"]) if pd.notna(candidate.get("track_id")) else None
            else:
                method = "linear"
                confidence = max(0.2, 1.0 - (segment["length"] / max(1.0, max_gap_frames + 1.0)))
                source_track_id = None
            apply_prediction_to_row(track_df, row_index, prediction, method, float(confidence), source_track_id)
            methods.append(method)
            confidences.append(float(confidence))

        log_item.update(
            {
                "method": "mixed" if len(set(methods)) > 1 else methods[0],
                "confidence": float(np.mean(confidences) if confidences else 0.0),
            }
        )
        segment_logs.append(log_item)

    smooth_interpolated_rows(track_df, smooth_window)

    ensure_parent_dir(paths["tracks_interpolated_csv"])
    track_df.to_csv(paths["tracks_interpolated_csv"], index=False, encoding="utf-8-sig")
    save_interpolated_trajectory(track_df, paths["interpolated_trajectory_png"])
    for segment in segment_logs:
        if not str(segment.get("method", "")).startswith("skipped"):
            save_segment_debug(segment, track_df, all_tracks, paths["debug_interpolation_dir"])

    interpolated_count = int(as_bool_series(track_df["interpolated_flag"]).sum())
    log = {
        "project": str(project_dir),
        "run_name": run_name,
        "created_at": utc_now_iso(),
        "source_tracks_raw_csv": path_for_project_json(project_dir, source_tracks_raw),
        "source_all_tracks_csv": path_for_project_json(project_dir, source_all_tracks),
        "output_tracks_interpolated_csv": path_for_project_json(project_dir, paths["tracks_interpolated_csv"]),
        "interpolated_trajectory_png": path_for_project_json(project_dir, paths["interpolated_trajectory_png"]),
        "max_gap_frames": int(max_gap_frames),
        "smooth_window": int(smooth_window),
        "lost_segment_count": len(segments),
        "interpolated_frame_count": interpolated_count,
        "segments": segment_logs,
    }
    save_json(paths["interpolation_log_json"], log)

    cache_paths = {
        "tracks_interpolated_csv": path_for_project_json(project_dir, paths["tracks_interpolated_csv"]),
        "interpolation_log_json": path_for_project_json(project_dir, paths["interpolation_log_json"]),
    }
    output_paths = {
        "interpolated_trajectory_png": path_for_project_json(project_dir, paths["interpolated_trajectory_png"])
    }
    if run_name:
        update_project_run(
            project,
            run_name,
            {
                "run_dir": path_for_project_json(project_dir, paths["run_dir"]),
                "cache_paths": cache_paths,
                "output_paths": output_paths,
                "interpolation": log,
            },
        )
    else:
        project["cache_paths"] = project.get("cache_paths", {})
        project["cache_paths"].update(cache_paths)
        project["output_paths"] = project.get("output_paths", {})
        project["output_paths"].update(output_paths)
        project["interpolation"] = log
    save_project(project_dir, project)
    return paths["tracks_interpolated_csv"], log


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        output_csv, log = interpolate_project(args.project, args.max_gap_frames, args.smooth_window, args.run_name)
        print_info(f"補間CSV: {output_csv}")
        print_info(f"補間フレーム数: {log['interpolated_frame_count']}")
        print_info(f"補間ログ: {get_project_paths(load_project(args.project)[1], args.run_name)['interpolation_log_json']}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("ユーザー操作により中断しました。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
