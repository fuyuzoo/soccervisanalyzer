from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from src.backend.identity_store import assignment_for_track_frame, identity_lookup, load_identity_store
from src.project.project_io import get_project_paths, load_project, resolve_project_path
from src.utils import AppError


def sanitize_json(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize_json(v) for v in value]
    try:
        import numpy as np
        import pandas as pd

        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            result = float(value)
            return result if math.isfinite(result) else None
        if value is pd.NA:
            return None
    except Exception:
        pass
    return value




def make_error(code: str = "backend_error", detail: str = "", hint: str = "") -> dict[str, str]:
    return {
        "code": str(code or "backend_error"),
        "detail": str(detail or ""),
        "hint": str(hint or ""),
    }


def success_response(message: str = "", data: Any = None) -> dict[str, Any]:
    return {
        "success": True,
        "message": message,
        "data": sanitize_json(data if data is not None else {}),
        "error": None,
    }


def error_response(
    message: str = "",
    code: str = "backend_error",
    detail: str = "",
    hint: str = "",
) -> dict[str, Any]:
    return {
        "success": False,
        "message": message,
        "data": None,
        "error": make_error(code=code, detail=detail, hint=hint),
    }


def standard_response(
    success: bool,
    message: str = "",
    data: Any = None,
    error: str | dict[str, Any] | None = None,
    code: str | None = None,
    hint: str = "",
) -> dict[str, Any]:
    if success:
        return success_response(message=message, data=data)
    if isinstance(error, dict):
        return {
            "success": False,
            "message": message,
            "data": None,
            "error": {
                "code": str(error.get("code") or code or "backend_error"),
                "detail": str(error.get("detail") or ""),
                "hint": str(error.get("hint") or hint or ""),
            },
        }
    return error_response(message=message, code=code or str(error or "backend_error"), detail=str(error or ""), hint=hint)

def project_paths(project_ref: str, run_name: str | None = None) -> tuple[dict[str, Any], Path, dict[str, Path]]:
    project, project_dir = load_project(project_ref)
    return project, project_dir, get_project_paths(project_dir, run_name=run_name)


def resolve_video_path(project: dict[str, Any], project_dir: Path) -> Path | None:
    path = resolve_project_path(project_dir, project.get("video_path"))
    if path and path.exists():
        return path
    original = project.get("original_video_path")
    if original:
        original_path = Path(original)
        if original_path.exists():
            return original_path
    return path


def read_csv(path: Path):
    import pandas as pd

    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def dataframe_frame_rows(path: Path, frame_index: int):
    df = read_csv(path)
    if df.empty or "frame_index" not in df.columns:
        return df.iloc[0:0]
    import pandas as pd

    frames = pd.to_numeric(df["frame_index"], errors="coerce")
    return df[frames == int(frame_index)].copy()


def choose_detections_csv(paths: dict[str, Path]) -> Path:
    if paths["players_tracks_standardized_csv"].exists():
        return paths["players_tracks_standardized_csv"]
    return paths["all_tracks_csv"]


def safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except Exception:
        return default


def safe_int(value: Any, default: int | None = None) -> int | None:
    try:
        if value is None or str(value) == "nan":
            return default
        return int(float(value))
    except Exception:
        return default


def row_get(row: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        try:
            value = row.get(name)
        except Exception:
            value = None
        if value is not None and str(value) != "nan":
            return value
    return default


def row_bbox(row: Any) -> dict[str, float | None]:
    return {
        "x1": safe_float(row_get(row, "bbox_x1")),
        "y1": safe_float(row_get(row, "bbox_y1")),
        "x2": safe_float(row_get(row, "bbox_x2")),
        "y2": safe_float(row_get(row, "bbox_y2")),
    }


def normalize_detection(row: Any, store: dict[str, Any], frame_index: int) -> dict[str, Any]:
    track_id = safe_int(row_get(row, "track_id"), -1)
    assignment = assignment_for_track_frame(store, int(track_id), frame_index) if track_id is not None else None
    identities = identity_lookup(store)
    identity = identities.get(str(assignment.get("identity_id"))) if assignment else None
    return {
        "frame_index": int(frame_index),
        "time_sec": safe_float(row_get(row, "time_sec")),
        "track_id": track_id,
        "tracklet_id": track_id,
        "bbox": row_bbox(row),
        "foot": {
            "x_px": safe_float(row_get(row, "foot_x_px", "foot_x")),
            "y_px": safe_float(row_get(row, "foot_y_px", "foot_y")),
            "x_m": safe_float(row_get(row, "pitch_x_m")),
            "y_m": safe_float(row_get(row, "pitch_y_m")),
        },
        "team_label": str(row_get(row, "team_label", default="unknown")),
        "role_label": str(row_get(row, "role_label", default="unknown")),
        "target_score": safe_float(row_get(row, "target_score")),
        "confidence": safe_float(row_get(row, "confidence")),
        "identity_id": assignment.get("identity_id") if assignment else None,
        "identity_confidence": safe_float(assignment.get("confidence")) if assignment else None,
        "identity_source": assignment.get("source") if assignment else None,
        "assignment_confidence": safe_float(assignment.get("confidence")) if assignment else None,
        "assignment_source": assignment.get("source") if assignment else None,
        "player_name": identity.get("player_name") if identity else None,
        "jersey_number": identity.get("jersey_number") if identity else None,
    }


def load_ball_for_frame(paths: dict[str, Path], frame_index: int) -> dict[str, Any] | None:
    source = paths["ball_tracks_corrected_csv"] if paths["ball_tracks_corrected_csv"].exists() else paths["ball_tracks_csv"]
    rows = dataframe_frame_rows(source, frame_index)
    if rows.empty:
        return None
    row = rows.iloc[0]
    return {
        "frame_index": int(frame_index),
        "time_sec": safe_float(row_get(row, "time_sec")),
        "ball_x_px": safe_float(row_get(row, "ball_x_px", "ball_x")),
        "ball_y_px": safe_float(row_get(row, "ball_y_px", "ball_y")),
        "ball_x_m": safe_float(row_get(row, "ball_x_m")),
        "ball_y_m": safe_float(row_get(row, "ball_y_m")),
        "confidence": safe_float(row_get(row, "confidence")),
        "detected_flag": bool(str(row_get(row, "detected_flag", default="false")).lower() in {"true", "1", "yes"}),
        "interpolated_flag": bool(str(row_get(row, "interpolated_flag", default="false")).lower() in {"true", "1", "yes"}),
        "source": str(row_get(row, "source", default=source.name)),
        "coordinate_system": str(row_get(row, "coordinate_system", default="unknown")),
    }


def load_possession_for_frame(paths: dict[str, Path], frame_index: int) -> dict[str, Any] | None:
    rows = dataframe_frame_rows(paths["possession_timeline_csv"], frame_index)
    if rows.empty:
        return None
    row = rows.iloc[0]
    return {str(col): sanitize_json(row.get(col)) for col in rows.columns}


def load_events_for_frame(paths: dict[str, Path], frame_index: int) -> list[dict[str, Any]]:
    events = []
    passes = read_csv(paths["pass_events_csv"])
    if not passes.empty:
        for _, row in passes.iterrows():
            start = safe_int(row_get(row, "start_frame"), -1)
            end = safe_int(row_get(row, "end_frame"), start)
            if start is not None and end is not None and start <= int(frame_index) <= end:
                events.append({str(col): sanitize_json(row.get(col)) for col in passes.columns})
    return events


def frame_result(project_ref: str, run_name: str, frame_index: int) -> dict[str, Any]:
    project, project_dir, paths = project_paths(project_ref, run_name)
    detection_csv = choose_detections_csv(paths)
    rows = dataframe_frame_rows(detection_csv, frame_index)
    store = load_identity_store(paths["cache_dir"])
    detections = [normalize_detection(row, store, int(frame_index)) for _, row in rows.iterrows()]
    time_sec = detections[0].get("time_sec") if detections else None
    if time_sec is None:
        fps = safe_float(project.get("fps"), 30.0) or 30.0
        time_sec = float(frame_index) / fps
    return {
        "project_name": project.get("project_name") or project_dir.name,
        "run_name": run_name,
        "frame_index": int(frame_index),
        "time_sec": time_sec,
        "source_detection_file": str(detection_csv),
        "detections": detections,
        "ball": load_ball_for_frame(paths, frame_index),
        "possession": load_possession_for_frame(paths, frame_index),
        "events": load_events_for_frame(paths, frame_index),
    }


def frame_summary(project_ref: str, run_name: str, frame_index: int) -> dict[str, Any]:
    data = frame_result(project_ref, run_name, frame_index)
    summary = {
        "project_name": data.get("project_name"),
        "run_name": run_name,
        "frame_index": frame_index,
        "time_sec": data.get("time_sec"),
        "detection_count": len(data.get("detections") or []),
        "team_counts": {},
        "ball_available": data.get("ball") is not None,
        "possession": data.get("possession"),
        "event_count": len(data.get("events") or []),
    }
    for det in data.get("detections") or []:
        team = str(det.get("team_label") or "unknown")
        summary["team_counts"][team] = int(summary["team_counts"].get(team, 0)) + 1
    return summary


def generate_overlay(project_ref: str, run_name: str, frame_index: int) -> Path:
    import cv2

    project, project_dir, paths = project_paths(project_ref, run_name)
    video = resolve_video_path(project, project_dir)
    if video is None or not video.exists():
        raise AppError("動画ファイルが見つかりません。project.json の video_path を確認してください。")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise AppError(f"動画を読み込めません: {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise AppError(f"フレームを読み込めません: frame={frame_index}")
    result = frame_result(project_ref, run_name, frame_index)
    colors = {"team_a": (255, 120, 40), "team_b": (60, 180, 255), "referee": (0, 255, 255), "unknown": (220, 220, 220)}
    for det in result["detections"]:
        bbox = det.get("bbox") or {}
        x1, y1, x2, y2 = [safe_int(bbox.get(key)) for key in ("x1", "y1", "x2", "y2")]
        if None in {x1, y1, x2, y2}:
            continue
        team = str(det.get("team_label") or "unknown")
        color = colors.get(team, colors["unknown"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_parts = [f"ID {det.get('track_id')}"]
        if det.get("identity_id"):
            label_parts.append(str(det.get("player_name") or det.get("identity_id")))
        if det.get("jersey_number"):
            label_parts.append(f"#{det.get('jersey_number')}")
        if team:
            label_parts.append(team)
        cv2.putText(frame, " | ".join(label_parts), (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    ball = result.get("ball") or {}
    bx = safe_int(ball.get("ball_x_px"))
    by = safe_int(ball.get("ball_y_px"))
    if bx is not None and by is not None:
        cv2.circle(frame, (bx, by), 8, (0, 255, 255), -1)
        cv2.putText(frame, "BALL", (bx + 10, by), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"frame {frame_index} / run {run_name}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2, cv2.LINE_AA)
    out_dir = paths["outputs_dir"] / "frame_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"frame_{int(frame_index):06d}.jpg"
    cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out_path


def load_reid_report(paths: dict[str, Path]) -> dict[str, Any]:
    report_path = paths["outputs_dir"] / "reid_similarity_report.json"
    if not report_path.exists():
        raise AppError("ReID report not found. Run /run/reid-extract first.")
    return json.loads(report_path.read_text(encoding="utf-8"))


