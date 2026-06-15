from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .utils import AppError, ensure_dir, load_json, save_json


PROJECTS_DIR = Path("projects")
PROJECT_FILE_NAME = "project.json"
PROJECT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_project_name(project_name: str) -> str:
    if not project_name:
        raise AppError("プロジェクト名を指定してください。")
    if not PROJECT_NAME_PATTERN.match(project_name):
        raise AppError("プロジェクト名には英数字、ハイフン、アンダースコアのみ使用できます。")
    return project_name


def project_dir_from_name(project_name: str, projects_root: str | Path = PROJECTS_DIR) -> Path:
    return Path(projects_root) / validate_project_name(project_name)


def resolve_project_dir(project_ref: str | Path) -> Path:
    ref = Path(project_ref)
    if ref.name == PROJECT_FILE_NAME:
        return ref.parent
    if ref.exists() and ref.is_dir():
        return ref
    if ref.exists() and ref.is_file():
        raise AppError(f"project.json またはプロジェクトフォルダを指定してください: {ref}")
    return project_dir_from_name(str(project_ref))


def project_json_path(project_dir: str | Path) -> Path:
    return Path(project_dir) / PROJECT_FILE_NAME


def ensure_project_dirs(project_dir: str | Path) -> dict[str, Path]:
    project_dir = Path(project_dir)
    paths = get_project_paths(project_dir)
    for key in ("project_dir", "source_dir", "cache_dir", "outputs_dir", "debug_dir", "debug_frames_dir"):
        ensure_dir(paths[key])
    return paths


def get_project_paths(project_dir: str | Path) -> dict[str, Path]:
    project_dir = Path(project_dir)
    return {
        "project_dir": project_dir,
        "project_json": project_dir / PROJECT_FILE_NAME,
        "source_dir": project_dir / "source",
        "cache_dir": project_dir / "cache",
        "outputs_dir": project_dir / "outputs",
        "debug_dir": project_dir / "debug",
        "debug_frames_dir": project_dir / "debug" / "frames",
        "tracks_raw_csv": project_dir / "cache" / "tracks_raw.csv",
        "tracks_corrected_csv": project_dir / "cache" / "tracks_corrected.csv",
        "lost_frames_csv": project_dir / "cache" / "lost_frames.csv",
        "track_log_json": project_dir / "cache" / "track_log.json",
        "pitch_config_json": project_dir / "cache" / "pitch_config.json",
        "result_video": project_dir / "outputs" / "result.mp4",
        "trajectory_png": project_dir / "outputs" / "trajectory.png",
        "track_analyzed_csv": project_dir / "outputs" / "track_analyzed.csv",
        "pitch_trajectory_png": project_dir / "outputs" / "pitch_trajectory.png",
        "heatmap_png": project_dir / "outputs" / "heatmap.png",
        "speed_graph_png": project_dir / "outputs" / "speed_graph.png",
        "summary_json": project_dir / "outputs" / "summary.json",
    }


def resolve_project_path(project_dir: str | Path, path_value: str | Path | None) -> Path | None:
    if path_value is None or str(path_value) == "":
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path
    return Path(project_dir) / path


def path_for_project_json(project_dir: str | Path, path_value: str | Path) -> str:
    path = Path(path_value)
    project_dir = Path(project_dir)
    try:
        return str(path.resolve().relative_to(project_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def load_project(project_ref: str | Path) -> tuple[dict[str, Any], Path]:
    project_dir = resolve_project_dir(project_ref)
    json_path = project_json_path(project_dir)
    if not json_path.exists():
        raise AppError(
            f"project.json が見つかりません: {json_path}\n"
            "先に create_project.py を実行してください。"
        )
    project = load_json(json_path)
    return project, project_dir


def save_project(project_dir: str | Path, project: dict[str, Any]) -> None:
    project["updated_at"] = utc_now_iso()
    save_json(project_json_path(project_dir), project)


def default_project_document(
    project_name: str,
    project_dir: str | Path,
    video_path: str | Path,
    original_video_path: str | Path,
    video_storage: str,
    fps: float,
    frame_width: int,
    frame_height: int,
    total_frames: int,
    model: str,
    device: str,
) -> dict[str, Any]:
    project_dir = Path(project_dir)
    paths = get_project_paths(project_dir)
    return {
        "project_name": project_name,
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "project_dir": str(project_dir),
        "video_path": path_for_project_json(project_dir, video_path),
        "original_video_path": str(Path(original_video_path).resolve()),
        "video_storage": video_storage,
        "fps": float(fps),
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "total_frames": int(total_frames),
        "model": model,
        "device": device,
        "target_player": {
            "start_frame": None,
            "initial_roi_xywh": None,
            "initial_track_id": None,
            "final_track_id": None,
        },
        "pitch": {
            "config_path": path_for_project_json(project_dir, paths["pitch_config_json"]),
            "pitch_width_m": 105.0,
            "pitch_height_m": 68.0,
            "calibration_frame_index": None,
        },
        "cache_paths": {
            "tracks_raw_csv": path_for_project_json(project_dir, paths["tracks_raw_csv"]),
            "tracks_corrected_csv": path_for_project_json(project_dir, paths["tracks_corrected_csv"]),
            "lost_frames_csv": path_for_project_json(project_dir, paths["lost_frames_csv"]),
            "track_log_json": path_for_project_json(project_dir, paths["track_log_json"]),
            "pitch_config_json": path_for_project_json(project_dir, paths["pitch_config_json"]),
        },
        "output_paths": {
            "result_video": path_for_project_json(project_dir, paths["result_video"]),
            "trajectory_png": path_for_project_json(project_dir, paths["trajectory_png"]),
            "track_analyzed_csv": path_for_project_json(project_dir, paths["track_analyzed_csv"]),
            "pitch_trajectory_png": path_for_project_json(project_dir, paths["pitch_trajectory_png"]),
            "heatmap_png": path_for_project_json(project_dir, paths["heatmap_png"]),
            "speed_graph_png": path_for_project_json(project_dir, paths["speed_graph_png"]),
            "summary_json": path_for_project_json(project_dir, paths["summary_json"]),
        },
        "tracking": {},
        "analysis": {},
        "summary": {},
    }
