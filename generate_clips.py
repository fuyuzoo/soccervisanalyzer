from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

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
from src.utils import AppError, configure_utf8_stdio, ensure_dir, print_error, print_info, save_json


TRACK_PRIORITY = [
    ("corrected", "tracks_corrected_csv"),
    ("interpolated", "tracks_interpolated_csv"),
    ("raw", "tracks_raw_csv"),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="解析結果から確認用のイベントクリップを自動生成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="project/runs/<run-name>/ のtracksを優先し、結果もrun配下へ保存")
    parser.add_argument("--pre-sec", type=float, default=3.0, help="イベント前に含める秒数")
    parser.add_argument("--post-sec", type=float, default=3.0, help="イベント後に含める秒数")
    parser.add_argument("--speed-outlier-km-h", type=float, default=40.0, help="異常速度判定しきい値")
    return parser


def as_bool_series(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(False, index=index)
    if series.dtype == bool:
        return series.fillna(False)
    text = series.fillna(False).astype(str).str.strip().str.lower()
    return text.isin(["true", "1", "1.0", "yes", "y"])


def choose_track_csv(paths: dict[str, Path], fallback_paths: dict[str, Path] | None = None) -> tuple[str, Path]:
    for source_name, key in TRACK_PRIORITY:
        for path in [paths[key], fallback_paths[key] if fallback_paths is not None else None]:
            if path is not None and path.exists():
                return source_name, path
    raise AppError(
        "クリップ生成に使える追跡CSVが見つかりません。\n"
        f"確認した場所: {paths['tracks_corrected_csv']}, {paths['tracks_interpolated_csv']}, {paths['tracks_raw_csv']}"
    )


def load_track_csv(track_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(track_path)
    except Exception as exc:
        raise AppError(f"追跡CSVを読み込めませんでした: {track_path}") from exc
    if df.empty:
        raise AppError(f"追跡CSVが空です: {track_path}")
    if "frame_index" not in df:
        raise AppError(f"追跡CSVに frame_index 列がありません: {track_path}")
    return df


def merge_analyzed_metrics(df: pd.DataFrame, analyzed_path: Path) -> pd.DataFrame:
    if not analyzed_path.exists():
        return df
    try:
        analyzed = pd.read_csv(analyzed_path)
    except Exception:
        return df
    if "frame_index" not in analyzed:
        return df
    metric_cols = [
        "speed_m_s",
        "speed_km_h",
        "distance_from_prev_m",
        "total_distance_m",
        "pitch_x_m",
        "pitch_y_m",
        "speed_outlier_flag",
        "sprint_flag",
    ]
    available = ["frame_index", *[col for col in metric_cols if col in analyzed]]
    if len(available) <= 1:
        return df
    merged = df.merge(analyzed[available], on="frame_index", how="left", suffixes=("", "_analyzed"))
    for col in metric_cols:
        analyzed_col = f"{col}_analyzed"
        if analyzed_col not in merged:
            continue
        if col in merged:
            merged[col] = merged[col].combine_first(merged[analyzed_col])
        else:
            merged[col] = merged[analyzed_col]
        merged = merged.drop(columns=[analyzed_col])
    return merged


def prepare_track(df: pd.DataFrame, fps: float, speed_outlier_km_h: float) -> pd.DataFrame:
    out = df.copy()
    out["frame_index"] = pd.to_numeric(out["frame_index"], errors="coerce")
    out = out.dropna(subset=["frame_index"]).copy()
    out["frame_index"] = out["frame_index"].astype(int)
    out = out.sort_values("frame_index").reset_index(drop=True)
    if out.empty:
        raise AppError("有効な frame_index を持つ行がありません。")

    if "time_sec" in out:
        out["time_sec"] = pd.to_numeric(out["time_sec"], errors="coerce")
    else:
        out["time_sec"] = np.nan
    out["time_sec"] = out["time_sec"].fillna(out["frame_index"] / max(fps, 1e-6))

    out["lost_flag"] = as_bool_series(out.get("lost_flag"), out.index)
    out["interpolated_flag"] = as_bool_series(out.get("interpolated_flag"), out.index)
    for col in ["foot_x", "foot_y", "speed_km_h", "speed_m_s", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["dt_sec"] = out["time_sec"].diff().fillna(1.0 / max(fps, 1e-6))
    out.loc[out["dt_sec"] <= 0, "dt_sec"] = 1.0 / max(fps, 1e-6)
    if {"foot_x", "foot_y"}.issubset(out.columns):
        dx = out["foot_x"].diff()
        dy = out["foot_y"].diff()
        out["speed_px_s"] = (np.sqrt(dx * dx + dy * dy) / out["dt_sec"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    else:
        out["speed_px_s"] = np.nan

    if "speed_m_s" in out and out["speed_m_s"].notna().any():
        out["acceleration_value"] = out["speed_m_s"].diff() / out["dt_sec"]
        out["acceleration_unit"] = "m/s^2"
    elif "speed_km_h" in out and out["speed_km_h"].notna().any():
        out["acceleration_value"] = out["speed_km_h"].diff() / out["dt_sec"]
        out["acceleration_unit"] = "km/h/s"
    else:
        out["acceleration_value"] = out["speed_px_s"].diff() / out["dt_sec"]
        out["acceleration_unit"] = "px/s^2"

    if "speed_outlier_flag" in out:
        out["speed_outlier_flag"] = as_bool_series(out["speed_outlier_flag"], out.index)
    elif "speed_km_h" in out and out["speed_km_h"].notna().any():
        out["speed_outlier_flag"] = out["speed_km_h"] >= float(speed_outlier_km_h)
    else:
        out["speed_outlier_flag"] = False
    return out


def resolve_source_video(project: dict[str, Any], project_dir: Path) -> Path:
    video_path = resolve_project_path(project_dir, project.get("video_path"))
    if video_path is None:
        raise AppError("project.json に video_path がありません。")
    if not video_path.exists():
        raise AppError(f"元動画が見つかりません: {video_path}")
    return video_path


def open_video(video_path: Path, fallback_fps: float) -> tuple[cv2.VideoCapture, float, int, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise AppError(f"動画を読み込めませんでした: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = fallback_fps if fallback_fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if width <= 0 or height <= 0:
        cap.release()
        raise AppError("動画の幅・高さを取得できませんでした。")
    return cap, fps, width, height, total_frames


def contiguous_spans(df: pd.DataFrame, flag: pd.Series) -> list[pd.DataFrame]:
    spans: list[pd.DataFrame] = []
    start = None
    flag_values = flag.fillna(False).tolist()
    for index, is_on in enumerate(flag_values):
        if is_on and start is None:
            start = index
        if start is not None and (not is_on or index == len(flag_values) - 1):
            end = index - 1 if not is_on else index
            spans.append(df.iloc[start : end + 1])
            start = None
    return spans


def add_point_event(
    events: list[dict[str, Any]],
    event_type: str,
    row: pd.Series,
    value: float,
    value_unit: str,
) -> None:
    source_frame = int(row["frame_index"])
    events.append(
        {
            "event_type": event_type,
            "event_start_frame": source_frame,
            "event_end_frame": source_frame,
            "source_frame": source_frame,
            "value": float(value),
            "value_unit": value_unit,
        }
    )


def add_span_event(
    events: list[dict[str, Any]],
    event_type: str,
    span: pd.DataFrame,
    value: float,
    value_unit: str,
    source_frame: int | None = None,
) -> None:
    if span.empty:
        return
    frame_values = span["frame_index"].astype(int).tolist()
    if source_frame is None:
        source_frame = int(frame_values[len(frame_values) // 2])
    events.append(
        {
            "event_type": event_type,
            "event_start_frame": int(frame_values[0]),
            "event_end_frame": int(frame_values[-1]),
            "source_frame": int(source_frame),
            "value": float(value),
            "value_unit": value_unit,
        }
    )


def collect_events(df: pd.DataFrame) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    valid = ~df["lost_flag"]

    if "speed_km_h" in df and df["speed_km_h"].notna().any():
        speed_series = df.loc[valid, "speed_km_h"].dropna()
        if not speed_series.empty:
            index = speed_series.idxmax()
            add_point_event(events, "max_speed", df.loc[index], speed_series.loc[index], "km/h")
    elif df["speed_px_s"].notna().any():
        speed_series = df.loc[valid, "speed_px_s"].dropna()
        if not speed_series.empty:
            index = speed_series.idxmax()
            add_point_event(events, "max_speed", df.loc[index], speed_series.loc[index], "px/s")

    acceleration = df.loc[valid, "acceleration_value"].replace([np.inf, -np.inf], np.nan).dropna()
    acceleration = acceleration[acceleration > 0]
    if not acceleration.empty:
        index = acceleration.idxmax()
        unit = str(df.loc[index, "acceleration_unit"]) if "acceleration_unit" in df else "unit/s^2"
        add_point_event(events, "acceleration", df.loc[index], acceleration.loc[index], unit)

    for span in contiguous_spans(df, df["lost_flag"]):
        add_span_event(events, "lost_events", span, len(span), "frames")

    for span in contiguous_spans(df, df["interpolated_flag"]):
        add_span_event(events, "interpolated_events", span, len(span), "frames")

    if "sprint_flag" in df:
        sprint_flag = as_bool_series(df["sprint_flag"], df.index)
        for span in contiguous_spans(df, sprint_flag):
            if "speed_km_h" in span and span["speed_km_h"].notna().any():
                max_speed = float(span["speed_km_h"].max())
                source_frame = int(span.loc[span["speed_km_h"].idxmax(), "frame_index"])
                add_span_event(events, "sprint_events", span, max_speed, "km/h", source_frame)
            else:
                add_span_event(events, "sprint_events", span, len(span), "frames")

    for span in contiguous_spans(df, df["speed_outlier_flag"]):
        if "speed_km_h" in span and span["speed_km_h"].notna().any():
            max_speed = float(span["speed_km_h"].max())
            source_frame = int(span.loc[span["speed_km_h"].idxmax(), "frame_index"])
            add_span_event(events, "speed_outliers", span, max_speed, "km/h", source_frame)
        else:
            add_span_event(events, "speed_outliers", span, len(span), "frames")
    return events


def event_clip_bounds(event: dict[str, Any], fps: float, total_frames: int, pre_sec: float, post_sec: float) -> tuple[int, int]:
    start = int(event["event_start_frame"] - round(pre_sec * fps))
    end = int(event["event_end_frame"] + round(post_sec * fps))
    start = max(0, start)
    if total_frames > 0:
        start = min(total_frames - 1, start)
        end = min(total_frames - 1, end)
    if end < start:
        end = start
    return start, end


def format_value(value: Any, unit: str | None, for_filename: bool = False) -> str:
    try:
        number = float(value)
        text = f"{number:.1f}"
    except (TypeError, ValueError):
        text = str(value)
    unit_text = unit or ""
    if for_filename:
        replacements = {
            "km/h": "kmh",
            "m/s^2": "ms2",
            "km/h/s": "kmhs",
            "px/s": "pxs",
            "px/s^2": "pxs2",
            "frames": "frames",
        }
        unit_text = replacements.get(unit_text, unit_text.replace("/", "").replace("^", "").replace(" ", ""))
        return f"{text}{unit_text}"
    return f"{text} {unit_text}".strip()


def event_file_prefix(event_type: str) -> str:
    return {
        "lost_events": "lost",
        "interpolated_events": "interpolated",
        "sprint_events": "sprint",
        "speed_outliers": "speed_outlier",
    }.get(event_type, event_type)


def build_clip_name(_index: int, event: dict[str, Any]) -> str:
    prefix = event_file_prefix(str(event["event_type"]))
    source_frame = int(event["source_frame"])
    value = event.get("value")
    unit = event.get("value_unit")
    if event["event_type"] in {"lost_events", "interpolated_events"}:
        return f"{prefix}_frame_{source_frame}_len_{int(round(float(value or 0)))}"
    return f"{prefix}_frame_{source_frame}_{format_value(value, unit, for_filename=True)}"


def row_for_frame(track_by_frame: dict[int, dict[str, Any]], frame_index: int) -> dict[str, Any] | None:
    row = track_by_frame.get(int(frame_index))
    if row is not None:
        return row
    return None


def draw_clip_overlay(
    frame,
    frame_index: int,
    fps: float,
    event: dict[str, Any],
    project_name: str,
    track_row: dict[str, Any] | None,
) -> None:
    event_type = str(event.get("event_type", "-"))
    value_text = format_value(event.get("value"), event.get("value_unit"))
    lines = [
        f"project: {project_name}",
        f"event: {event_type}",
        f"frame: {frame_index}",
        f"time_sec: {frame_index / max(fps, 1e-6):.2f}",
        f"value: {value_text}",
    ]
    padding = 10
    line_height = 24
    box_width = 430
    box_height = padding * 2 + line_height * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (12 + box_width, 12 + box_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for index, text in enumerate(lines):
        y = 12 + padding + 18 + index * line_height
        cv2.putText(frame, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    if not track_row:
        return
    try:
        bbox = [float(track_row[key]) for key in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
    except (KeyError, TypeError, ValueError):
        return
    if any(np.isnan(bbox)):
        return
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 230, 255), 3)
    cv2.putText(frame, "TARGET", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 230, 255), 2, cv2.LINE_AA)


def cut_clip(
    video_path: Path,
    output_path: Path,
    start_frame: int,
    end_frame: int,
    fps: float,
    frame_size: tuple[int, int],
    event: dict[str, Any],
    project_name: str,
    track_by_frame: dict[int, dict[str, Any]],
    has_overlay: bool,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise AppError(f"動画を読み込めませんでした: {video_path}")
    ensure_dir(output_path.parent)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        frame_size,
    )
    if not writer.isOpened():
        cap.release()
        raise AppError(f"クリップを書き出せませんでした: {output_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written = 0
    for frame_index in range(start_frame, end_frame + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] != frame_size[0] or frame.shape[0] != frame_size[1]:
            frame = cv2.resize(frame, frame_size)
        if has_overlay:
            draw_clip_overlay(frame, frame_index, fps, event, project_name, row_for_frame(track_by_frame, frame_index))
        writer.write(frame)
        written += 1
    writer.release()
    cap.release()
    return written

def generate_clips(
    project_ref: str | Path,
    pre_sec: float,
    post_sec: float,
    speed_outlier_km_h: float,
    run_name: str | None = None,
) -> tuple[Path, dict]:
    project, project_dir = load_project(project_ref)
    paths = ensure_project_dirs(project_dir, run_name=run_name) if run_name else get_project_paths(project_dir)
    root_paths = get_project_paths(project_dir)
    ensure_dir(paths["clips_dir"])

    video_path = resolve_source_video(project, project_dir)
    fallback_fps = float(project.get("fps") or 30.0)
    cap, fps, width, height, total_video_frames = open_video(video_path, fallback_fps)
    cap.release()

    source_name, track_path = choose_track_csv(paths, root_paths if run_name else None)
    df = load_track_csv(track_path)
    analyzed_path = paths["track_analyzed_csv"] if paths["track_analyzed_csv"].exists() else root_paths["track_analyzed_csv"]
    df = merge_analyzed_metrics(df, analyzed_path)
    df = prepare_track(df, fps, speed_outlier_km_h)
    track_by_frame = df.set_index("frame_index").to_dict(orient="index")
    project_name = str(project.get("project_name") or project_dir.name)

    events = collect_events(df)
    clips: list[dict[str, Any]] = []
    for index, event in enumerate(events, start=1):
        start_frame, end_frame = event_clip_bounds(event, fps, total_video_frames, pre_sec, post_sec)
        clip_name = build_clip_name(index, event)
        output_path = paths["clips_dir"] / f"{clip_name}.mp4"
        written_frames = cut_clip(
            video_path,
            output_path,
            start_frame,
            end_frame,
            fps,
            (width, height),
            event,
            project_name,
            track_by_frame,
            has_overlay=True,
        )
        if written_frames <= 0:
            continue
        clips.append(
            {
                "clip_name": clip_name,
                "event_type": event["event_type"],
                "start_frame": int(start_frame),
                "end_frame": int(end_frame),
                "start_time_sec": float(start_frame / fps),
                "end_time_sec": float(end_frame / fps),
                "source_frame": int(event["source_frame"]),
                "value": event["value"],
                "value_unit": event.get("value_unit"),
                "has_overlay": True,
                "output_path": str(output_path),
            }
        )

    manifest = {
        "project": str(project_dir),
        "run_name": run_name,
        "created_at": utc_now_iso(),
        "video_path": str(video_path),
        "track_source": source_name,
        "track_path": str(track_path),
        "source_track_file": str(track_path),
        "pre_sec": float(pre_sec),
        "post_sec": float(post_sec),
        "fps": float(fps),
        "frame_width": int(width),
        "frame_height": int(height),
        "has_overlay": True,
        "clip_count": len(clips),
        "clips": clips,
    }
    save_json(paths["clips_manifest_json"], manifest)

    output_paths = {
        "clips_dir": path_for_project_json(project_dir, paths["clips_dir"]),
        "clips_manifest_json": path_for_project_json(project_dir, paths["clips_manifest_json"]),
    }
    clips_data = {
        "generated_at": manifest["created_at"],
        "manifest_path": path_for_project_json(project_dir, paths["clips_manifest_json"]),
        "clip_count": len(clips),
        "track_source": source_name,
        "pre_sec": float(pre_sec),
        "post_sec": float(post_sec),
    }
    if run_name:
        update_project_run(
            project,
            run_name,
            {
                "run_dir": path_for_project_json(project_dir, paths["run_dir"]),
                "output_paths": output_paths,
                "clips": clips_data,
            },
        )
    else:
        project["output_paths"] = project.get("output_paths", {})
        project["output_paths"].update(output_paths)
        project["clips"] = clips_data
    save_project(project_dir, project)
    return paths["clips_manifest_json"], manifest


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        manifest_path, manifest = generate_clips(
            args.project,
            pre_sec=max(0.0, args.pre_sec),
            post_sec=max(0.0, args.post_sec),
            speed_outlier_km_h=args.speed_outlier_km_h,
            run_name=args.run_name,
        )
        print_info(f"クリップmanifest: {manifest_path}")
        print_info(f"生成クリップ数: {manifest.get('clip_count', 0)}")
        if manifest.get("clip_count", 0) == 0:
            print_info("対象イベントが見つからなかったため、クリップは生成されませんでした。")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("ユーザー操作により中断しました。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
