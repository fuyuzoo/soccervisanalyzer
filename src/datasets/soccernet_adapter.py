from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from src.match_analysis.common import write_csv, write_json
from src.project.project_io import default_project_document, ensure_project_dirs, save_project
from src.utils import AppError


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi"}
ANNOTATION_NAMES = ["Labels-v2.json", "Labels.json", "annotations.json", "events.json"]


def find_video_file(dataset_root: str | Path, game_id: str) -> Path:
    game_dir = Path(dataset_root) / game_id
    if not game_dir.exists():
        raise AppError(f"SoccerNet gameフォルダが見つかりません: {game_dir}")
    candidates = [path for path in game_dir.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS]
    if not candidates:
        raise AppError(f"動画ファイルが見つかりません: {game_dir}")
    candidates.sort(key=lambda path: (len(path.parts), path.name.lower()))
    return candidates[0]


def find_annotation_file(dataset_root: str | Path, game_id: str) -> Path | None:
    game_dir = Path(dataset_root) / game_id
    for name in ANNOTATION_NAMES:
        matches = list(game_dir.rglob(name))
        if matches:
            return matches[0]
    json_files = [path for path in game_dir.rglob("*.json") if path.is_file()]
    return json_files[0] if json_files else None


def _parse_game_time(value: Any) -> tuple[int | None, float | None]:
    text = str(value or "").strip()
    if not text:
        return None, None
    half = None
    if "-" in text:
        left, right = text.split("-", 1)
        try:
            half = int(left.strip())
        except ValueError:
            half = None
        text = right.strip()
    parts = text.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
            return half, hours * 3600.0 + minutes * 60.0 + seconds
        if len(parts) == 2:
            minutes, seconds = int(parts[0]), float(parts[1])
            return half, minutes * 60.0 + seconds
        return half, float(text)
    except ValueError:
        return half, None


def _event_time_seconds(item: dict[str, Any]) -> tuple[int | None, float | None]:
    if item.get("time_sec") is not None:
        try:
            return item.get("half"), float(item["time_sec"])
        except Exception:
            pass
    if item.get("position") is not None:
        try:
            return item.get("half"), float(item["position"]) / 1000.0
        except Exception:
            pass
    if item.get("gameTime") is not None:
        return _parse_game_time(item.get("gameTime"))
    if item.get("game_time") is not None:
        return _parse_game_time(item.get("game_time"))
    return None, None


def load_annotation_events(annotation_json: str | Path | None, fps: float | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    if annotation_json is None:
        return pd.DataFrame(columns=["event_time_sec", "event_frame", "event_type", "half", "label", "confidence", "raw_json"]), {}
    path = Path(annotation_json)
    if not path.exists():
        return pd.DataFrame(), {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        items = data.get("annotations") or data.get("events") or data.get("labels") or []
        metadata = {key: value for key, value in data.items() if key not in {"annotations", "events", "labels"}}
    elif isinstance(data, list):
        items = data
        metadata = {}
    else:
        items = []
        metadata = {}

    rows: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        half, time_sec = _event_time_seconds(item)
        label = item.get("label") or item.get("event_type") or item.get("type") or "unknown"
        frame = None
        if time_sec is not None and fps and fps > 0:
            frame = int(round(time_sec * float(fps)))
        rows.append(
            {
                "event_time_sec": time_sec,
                "event_frame": frame,
                "event_type": str(label),
                "half": half,
                "label": str(label),
                "confidence": item.get("confidence"),
                "team": item.get("team"),
                "player": item.get("player"),
                "raw_json": json.dumps(item, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows), metadata


def _read_video_info(video_path: Path) -> tuple[float, int, int, int]:
    from src.video_io import VideoReader

    reader = VideoReader(video_path)
    try:
        info = reader.info
        return float(info.fps), int(info.width), int(info.height), int(info.frame_count)
    finally:
        reader.release()


def create_project_from_video(
    output_project: str | Path,
    video_path: str | Path,
    original_video_path: str | Path | None = None,
    copy_video: bool = False,
    metadata: dict[str, Any] | None = None,
    events: pd.DataFrame | None = None,
) -> Path:
    output_project = Path(output_project)
    if output_project.exists():
        raise AppError(f"出力projectは既に存在します: {output_project}")
    source_video = Path(video_path).resolve()
    if not source_video.exists():
        raise AppError(f"動画ファイルが見つかりません: {source_video}")
    paths = ensure_project_dirs(output_project)
    if copy_video:
        stored_video = paths["source_dir"] / source_video.name
        shutil.copy2(source_video, stored_video)
        video_storage = "copy"
    else:
        stored_video = source_video
        video_storage = "reference"

    fps, width, height, total_frames = _read_video_info(stored_video)
    project = default_project_document(
        project_name=output_project.name,
        project_dir=output_project,
        video_path=stored_video,
        original_video_path=original_video_path or source_video,
        video_storage=video_storage,
        fps=fps,
        frame_width=width,
        frame_height=height,
        total_frames=total_frames,
        model="yolov8n.pt",
        device="auto",
    )
    project["dataset"] = metadata or {}
    save_project(output_project, project)
    if metadata:
        write_json(paths["soccernet_metadata_json"], metadata)
    if events is not None:
        write_csv(paths["soccernet_events_csv"], events)
    return output_project


def import_soccernet_project(
    dataset_root: str | Path,
    game_id: str,
    output_project: str | Path,
    copy_video: bool = False,
) -> tuple[Path, dict[str, Any], pd.DataFrame]:
    video_path = find_video_file(dataset_root, game_id)
    annotation_path = find_annotation_file(dataset_root, game_id)
    fps, width, height, total_frames = _read_video_info(video_path)
    events, annotation_metadata = load_annotation_events(annotation_path, fps=fps)
    metadata = {
        "dataset_type": "soccernet",
        "dataset_root": str(Path(dataset_root).resolve()),
        "game_id": game_id,
        "video_path": str(video_path.resolve()),
        "annotation_path": str(annotation_path.resolve()) if annotation_path else None,
        "fps": fps,
        "frame_width": width,
        "frame_height": height,
        "total_frames": total_frames,
        "event_count": int(len(events)),
        "annotation_metadata": annotation_metadata,
    }
    project_dir = create_project_from_video(
        output_project=output_project,
        video_path=video_path,
        original_video_path=video_path,
        copy_video=copy_video,
        metadata=metadata,
        events=events,
    )
    return project_dir, metadata, events
