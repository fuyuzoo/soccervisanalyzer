from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .utils import AppError, ensure_dir, load_json, save_json


PROJECTS_DIR = Path("projects")
PROJECT_FILE_NAME = "project.json"
PROJECT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
RUN_NAME_PATTERN = PROJECT_NAME_PATTERN


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_project_name(project_name: str) -> str:
    if not project_name:
        raise AppError("プロジェクト名を指定してください。")
    if not PROJECT_NAME_PATTERN.match(project_name):
        raise AppError("プロジェクト名には英数字、ハイフン、アンダースコアのみ使用できます。")
    return project_name


def validate_run_name(run_name: str | None) -> str | None:
    if run_name is None:
        return None
    run_name = str(run_name).strip()
    if not run_name:
        return None
    if not RUN_NAME_PATTERN.match(run_name):
        raise AppError("run名には英数字、ハイフン、アンダースコアのみ使用できます。")
    return run_name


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


def ensure_project_dirs(project_dir: str | Path, run_name: str | None = None) -> dict[str, Path]:
    project_dir = Path(project_dir)
    paths = get_project_paths(project_dir, run_name=run_name)
    for key in (
        "project_dir",
        "source_dir",
        "cache_dir",
        "outputs_dir",
        "clips_dir",
        "debug_dir",
        "debug_frames_dir",
        "debug_interpolation_dir",
        "possession_debug_frames_dir",
        "runs_dir",
    ):
        ensure_dir(paths[key])
    if paths.get("run_dir") is not None:
        ensure_dir(paths["run_dir"])
    return paths


def get_project_paths(project_dir: str | Path, run_name: str | None = None) -> dict[str, Path]:
    project_dir = Path(project_dir)
    run_name = validate_run_name(run_name)
    runs_dir = project_dir / "runs"
    run_dir = runs_dir / run_name if run_name else None
    storage_dir = run_dir or project_dir
    return {
        "project_dir": project_dir,
        "runs_dir": runs_dir,
        "run_name": run_name,
        "run_dir": run_dir,
        "run_config_json": (run_dir / "run_config.json") if run_dir else project_dir / "run_config.json",
        "project_json": project_dir / PROJECT_FILE_NAME,
        "source_dir": project_dir / "source",
        "cache_dir": storage_dir / "cache",
        "outputs_dir": storage_dir / "outputs",
        "clips_dir": storage_dir / "outputs" / "clips",
        "debug_dir": storage_dir / "debug",
        "debug_frames_dir": storage_dir / "debug" / "frames",
        "debug_interpolation_dir": storage_dir / "debug" / "interpolation",
        "tracks_raw_csv": storage_dir / "cache" / "tracks_raw.csv",
        "all_tracks_csv": storage_dir / "cache" / "all_tracks.csv",
        "tracks_interpolated_csv": storage_dir / "cache" / "tracks_interpolated.csv",
        "tracks_corrected_csv": storage_dir / "cache" / "tracks_corrected.csv",
        "lost_frames_csv": storage_dir / "cache" / "lost_frames.csv",
        "interpolation_log_json": storage_dir / "cache" / "interpolation_log.json",
        "track_log_json": storage_dir / "cache" / "track_log.json",
        "mask_analytics_csv": storage_dir / "cache" / "mask_analytics.csv",
        "target_profile_json": storage_dir / "cache" / "target_profile.json",
        "pitch_config_json": storage_dir / "cache" / "pitch_config.json",
        "result_video": storage_dir / "outputs" / "result.mp4",
        "pitch_calibration_overlay_png": storage_dir / "outputs" / "pitch_calibration_overlay.png",
        "pitch_warp_preview_png": storage_dir / "outputs" / "pitch_warp_preview.png",
        "trajectory_png": storage_dir / "outputs" / "trajectory.png",
        "interpolated_trajectory_png": storage_dir / "outputs" / "interpolated_trajectory.png",
        "track_comparison_png": storage_dir / "outputs" / "track_comparison.png",
        "track_comparison_report_json": storage_dir / "outputs" / "track_comparison_report.json",
        "team_classification_report_json": storage_dir / "outputs" / "team_classification_report.json",
        "role_classification_report_json": storage_dir / "outputs" / "role_classification_report.json",
        "analysis_report_json": storage_dir / "outputs" / "analysis_report.json",
        "analysis_report_md": storage_dir / "outputs" / "analysis_report.md",
        "zone_statistics_json": storage_dir / "outputs" / "zone_statistics.json",
        "position_estimation_json": storage_dir / "outputs" / "position_estimation.json",
        "sprint_report_json": storage_dir / "outputs" / "sprint_report.json",
        "activity_report_json": storage_dir / "outputs" / "activity_report.json",
        "movement_timeline_csv": storage_dir / "outputs" / "movement_timeline.csv",
        "speed_profile_json": storage_dir / "outputs" / "speed_profile.json",
        "movement_network_json": storage_dir / "outputs" / "movement_network.json",
        "position_stability_json": storage_dir / "outputs" / "position_stability.json",
        "zone_transition_json": storage_dir / "outputs" / "zone_transition.json",
        "direction_map_png": storage_dir / "outputs" / "direction_map.png",
        "activity_timeline_png": storage_dir / "outputs" / "activity_timeline.png",
        "movement_network_png": storage_dir / "outputs" / "movement_network.png",
        "acceleration_graph_png": storage_dir / "outputs" / "acceleration_graph.png",
        "zone_transition_png": storage_dir / "outputs" / "zone_transition.png",
        "validation_report_json": storage_dir / "outputs" / "validation_report.json",
        "validation_report_md": storage_dir / "outputs" / "validation_report.md",
        "track_analyzed_csv": storage_dir / "outputs" / "track_analyzed.csv",
        "pitch_trajectory_png": storage_dir / "outputs" / "pitch_trajectory.png",
        "heatmap_png": storage_dir / "outputs" / "heatmap.png",
        "heatmap_occupancy_png": storage_dir / "outputs" / "heatmap_occupancy.png",
        "heatmap_movement_png": storage_dir / "outputs" / "heatmap_movement.png",
        "speed_graph_png": storage_dir / "outputs" / "speed_graph.png",
        "summary_json": storage_dir / "outputs" / "summary.json",
        "clips_manifest_json": storage_dir / "outputs" / "clips" / "clips_manifest.json",
        "ball_tracks_csv": storage_dir / "outputs" / "ball_tracks.csv",
        "ball_tracks_corrected_csv": storage_dir / "outputs" / "ball_tracks_corrected.csv",
        "ball_annotations_csv": storage_dir / "outputs" / "ball_annotations.csv",
        "ball_autotrack_report_json": storage_dir / "outputs" / "ball_autotrack_report.json",
        "ball_interpolation_report_json": storage_dir / "outputs" / "ball_interpolation_report.json",
        "ball_detection_debug_video": storage_dir / "outputs" / "ball_detection_debug.mp4",
        "ball_detection_report_json": storage_dir / "outputs" / "ball_detection_report.json",
        "ball_trajectory_png": storage_dir / "outputs" / "ball_trajectory.png",
        "possession_timeline_csv": storage_dir / "outputs" / "possession_timeline.csv",
        "possession_report_json": storage_dir / "outputs" / "possession_report.json",
        "possession_graph_png": storage_dir / "outputs" / "possession_graph.png",
        "possession_threshold_sweep_csv": storage_dir / "outputs" / "possession_threshold_sweep.csv",
        "possession_threshold_sweep_png": storage_dir / "outputs" / "possession_threshold_sweep.png",
        "possession_threshold_sweep_report_json": storage_dir / "outputs" / "possession_threshold_sweep_report.json",
        "possession_debug_frames_dir": storage_dir / "outputs" / "possession_debug_frames",
        "possession_debug_contact_sheet_png": storage_dir / "outputs" / "possession_debug_contact_sheet.png",
        "possession_distance_histogram_png": storage_dir / "outputs" / "possession_distance_histogram.png",
        "possession_nearest_distance_timeline_png": storage_dir / "outputs" / "possession_nearest_distance_timeline.png",
        "possession_debug_report_json": storage_dir / "outputs" / "possession_debug_report.json",
        "players_tracks_standardized_csv": storage_dir / "outputs" / "players_tracks_standardized.csv",
        "players_tracks_report_json": storage_dir / "outputs" / "players_tracks_report.json",
        "player_track_quality_csv": storage_dir / "outputs" / "player_track_quality.csv",
        "player_track_quality_report_json": storage_dir / "outputs" / "player_track_quality_report.json",
        "player_track_quality_png": storage_dir / "outputs" / "player_track_quality.png",
        "all_players_trajectory_png": storage_dir / "outputs" / "all_players_trajectory.png",
        "team_trajectories_png": storage_dir / "outputs" / "team_trajectories.png",
        "player_presence_timeline_png": storage_dir / "outputs" / "player_presence_timeline.png",
        "soccernet_metadata_json": storage_dir / "cache" / "soccernet_metadata.json",
        "soccernet_events_csv": storage_dir / "cache" / "soccernet_events.csv",
        "event_alignment_csv": storage_dir / "outputs" / "event_alignment.csv",
        "event_alignment_report_json": storage_dir / "outputs" / "event_alignment_report.json",
        "tracking_evaluation_report_json": storage_dir / "outputs" / "tracking_evaluation_report.json",
        "tracking_evaluation_md": storage_dir / "outputs" / "tracking_evaluation.md",
        "match_analysis_evaluation_report_json": storage_dir / "outputs" / "match_analysis_evaluation_report.json",
        "match_analysis_evaluation_md": storage_dir / "outputs" / "match_analysis_evaluation.md",
        "pass_events_csv": storage_dir / "outputs" / "pass_events.csv",
        "pass_network_json": storage_dir / "outputs" / "pass_network.json",
        "pass_network_png": storage_dir / "outputs" / "pass_network.png",
        "pass_report_json": storage_dir / "outputs" / "pass_report.json",
        "team_shape_timeline_csv": storage_dir / "outputs" / "team_shape_timeline.csv",
        "team_shape_report_json": storage_dir / "outputs" / "team_shape_report.json",
        "formation_map_png": storage_dir / "outputs" / "formation_map.png",
        "team_shape_graph_png": storage_dir / "outputs" / "team_shape_graph.png",
        "pressing_timeline_csv": storage_dir / "outputs" / "pressing_timeline.csv",
        "pressing_report_json": storage_dir / "outputs" / "pressing_report.json",
        "pressing_graph_png": storage_dir / "outputs" / "pressing_graph.png",
        "offside_line_timeline_csv": storage_dir / "outputs" / "offside_line_timeline.csv",
        "offside_line_preview_png": storage_dir / "outputs" / "offside_line_preview.png",
        "offside_line_report_json": storage_dir / "outputs" / "offside_line_report.json",
        "match_analysis_report_json": storage_dir / "outputs" / "match_analysis_report.json",
        "match_analysis_report_md": storage_dir / "outputs" / "match_analysis_report.md",
        "match_validation_report_json": storage_dir / "outputs" / "match_validation_report.json",
        "match_validation_report_md": storage_dir / "outputs" / "match_validation_report.md",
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


def update_project_run(project: dict[str, Any], run_name: str, run_data: dict[str, Any]) -> None:
    run_name = validate_run_name(run_name)
    if run_name is None:
        return
    project["runs"] = project.get("runs", {})
    current = project["runs"].get(run_name, {})
    current.update(run_data)
    current["updated_at"] = utc_now_iso()
    project["runs"][run_name] = current


def list_project_runs(project_dir: str | Path) -> list[str]:
    runs_dir = Path(project_dir) / "runs"
    if not runs_dir.exists():
        return []
    return sorted(path.name for path in runs_dir.iterdir() if path.is_dir())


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
    tracker: str = "bytetrack.yaml",
    imgsz: int = 1280,
    conf: float = 0.25,
    iou: float = 0.7,
    referee_filter_enabled: bool = True,
    team_filter_enabled: bool = True,
    target_team: str = "team_a",
    strict_target_lock: bool = False,
    min_target_score: float = 0.45,
    max_pixel_jump: float | None = None,
    max_meter_jump: float = 2.0,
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
        "tracker": tracker,
        "imgsz": int(imgsz),
        "conf": float(conf),
        "iou": float(iou),
        "referee_filter_enabled": bool(referee_filter_enabled),
        "team_filter_enabled": bool(team_filter_enabled),
        "target_team": target_team,
        "strict_target_lock": bool(strict_target_lock),
        "min_target_score": float(min_target_score),
        "max_pixel_jump": max_pixel_jump,
        "max_meter_jump": float(max_meter_jump),
        "target_player": {
            "start_frame": None,
            "initial_roi_xywh": None,
            "initial_track_id": None,
            "final_track_id": None,
            "profile_path": path_for_project_json(project_dir, paths["target_profile_json"]),
            "target_team": target_team,
        },
        "pitch": {
            "config_path": path_for_project_json(project_dir, paths["pitch_config_json"]),
            "overlay_path": path_for_project_json(project_dir, paths["pitch_calibration_overlay_png"]),
            "warp_preview_path": path_for_project_json(project_dir, paths["pitch_warp_preview_png"]),
            "pitch_width_m": 105.0,
            "pitch_height_m": 68.0,
            "calibration_frame_index": None,
        },
        "cache_paths": {
            "tracks_raw_csv": path_for_project_json(project_dir, paths["tracks_raw_csv"]),
            "all_tracks_csv": path_for_project_json(project_dir, paths["all_tracks_csv"]),
            "tracks_interpolated_csv": path_for_project_json(project_dir, paths["tracks_interpolated_csv"]),
            "tracks_corrected_csv": path_for_project_json(project_dir, paths["tracks_corrected_csv"]),
            "lost_frames_csv": path_for_project_json(project_dir, paths["lost_frames_csv"]),
            "track_log_json": path_for_project_json(project_dir, paths["track_log_json"]),
            "mask_analytics_csv": path_for_project_json(project_dir, paths["mask_analytics_csv"]),
            "interpolation_log_json": path_for_project_json(project_dir, paths["interpolation_log_json"]),
            "target_profile_json": path_for_project_json(project_dir, paths["target_profile_json"]),
            "pitch_config_json": path_for_project_json(project_dir, paths["pitch_config_json"]),
        },
        "output_paths": {
            "result_video": path_for_project_json(project_dir, paths["result_video"]),
            "clips_dir": path_for_project_json(project_dir, paths["clips_dir"]),
            "clips_manifest_json": path_for_project_json(project_dir, paths["clips_manifest_json"]),
            "pitch_calibration_overlay_png": path_for_project_json(project_dir, paths["pitch_calibration_overlay_png"]),
            "pitch_warp_preview_png": path_for_project_json(project_dir, paths["pitch_warp_preview_png"]),
            "trajectory_png": path_for_project_json(project_dir, paths["trajectory_png"]),
            "interpolated_trajectory_png": path_for_project_json(project_dir, paths["interpolated_trajectory_png"]),
            "track_comparison_png": path_for_project_json(project_dir, paths["track_comparison_png"]),
            "track_comparison_report_json": path_for_project_json(project_dir, paths["track_comparison_report_json"]),
            "team_classification_report_json": path_for_project_json(
                project_dir, paths["team_classification_report_json"]
            ),
            "role_classification_report_json": path_for_project_json(
                project_dir, paths["role_classification_report_json"]
            ),
            "analysis_report_json": path_for_project_json(project_dir, paths["analysis_report_json"]),
            "analysis_report_md": path_for_project_json(project_dir, paths["analysis_report_md"]),
            "zone_statistics_json": path_for_project_json(project_dir, paths["zone_statistics_json"]),
            "position_estimation_json": path_for_project_json(project_dir, paths["position_estimation_json"]),
            "sprint_report_json": path_for_project_json(project_dir, paths["sprint_report_json"]),
            "activity_report_json": path_for_project_json(project_dir, paths["activity_report_json"]),
            "movement_timeline_csv": path_for_project_json(project_dir, paths["movement_timeline_csv"]),
            "speed_profile_json": path_for_project_json(project_dir, paths["speed_profile_json"]),
            "movement_network_json": path_for_project_json(project_dir, paths["movement_network_json"]),
            "position_stability_json": path_for_project_json(project_dir, paths["position_stability_json"]),
            "zone_transition_json": path_for_project_json(project_dir, paths["zone_transition_json"]),
            "direction_map_png": path_for_project_json(project_dir, paths["direction_map_png"]),
            "activity_timeline_png": path_for_project_json(project_dir, paths["activity_timeline_png"]),
            "movement_network_png": path_for_project_json(project_dir, paths["movement_network_png"]),
            "acceleration_graph_png": path_for_project_json(project_dir, paths["acceleration_graph_png"]),
            "zone_transition_png": path_for_project_json(project_dir, paths["zone_transition_png"]),
            "validation_report_json": path_for_project_json(project_dir, paths["validation_report_json"]),
            "validation_report_md": path_for_project_json(project_dir, paths["validation_report_md"]),
            "track_analyzed_csv": path_for_project_json(project_dir, paths["track_analyzed_csv"]),
            "pitch_trajectory_png": path_for_project_json(project_dir, paths["pitch_trajectory_png"]),
            "heatmap_png": path_for_project_json(project_dir, paths["heatmap_png"]),
            "heatmap_occupancy_png": path_for_project_json(project_dir, paths["heatmap_occupancy_png"]),
            "heatmap_movement_png": path_for_project_json(project_dir, paths["heatmap_movement_png"]),
            "speed_graph_png": path_for_project_json(project_dir, paths["speed_graph_png"]),
            "summary_json": path_for_project_json(project_dir, paths["summary_json"]),
        },
        "tracking": {},
        "analysis": {},
        "summary": {},
        "runs": {},
    }
