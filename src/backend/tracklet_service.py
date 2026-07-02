from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.backend.identity_store import assignment_for_track_frame, identity_lookup, load_identity_store
from src.project.project_io import ensure_project_dirs, load_project, resolve_project_path
from src.utils import AppError


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_csv_or_empty(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def tracklet_paths(paths: dict[str, Path]) -> dict[str, Path]:
    return {
        "summary_json": paths["cache_dir"] / "tracklet_summary.json",
        "contact_sheet_png": paths["outputs_dir"] / "tracklet_contact_sheet.png",
        "crops_dir": paths["outputs_dir"] / "tracklet_crops",
    }


def choose_track_source(paths: dict[str, Path]) -> Path:
    if paths["players_tracks_standardized_csv"].exists():
        return paths["players_tracks_standardized_csv"]
    return paths["all_tracks_csv"]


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


def normalize_tracks(df: pd.DataFrame) -> pd.DataFrame:
    required = {"frame_index", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise AppError(f"tracklet summaryに必要な列が足りません: {missing}")
    out = df.copy()
    for col in ["frame_index", "time_sec", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "confidence", "target_score"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["frame_index", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"])
    out["frame_index"] = out["frame_index"].astype(int)
    out["track_id"] = out["track_id"].astype(int)
    if "team_label" not in out.columns:
        out["team_label"] = "unknown"
    if "role_label" not in out.columns:
        out["role_label"] = "unknown"
    if "confidence" not in out.columns:
        out["confidence"] = np.nan
    if "target_score" not in out.columns:
        out["target_score"] = np.nan
    return out.sort_values(["track_id", "frame_index"]).reset_index(drop=True)


def mode_label(series: pd.Series, default: str = "unknown") -> str:
    values = series.dropna().astype(str)
    values = values[values.str.len() > 0]
    if values.empty:
        return default
    mode = values.mode()
    return str(mode.iloc[0]) if not mode.empty else default


def assignment_payload(store: dict[str, Any], track_id: int, frame_start: int, frame_end: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    assignment = assignment_for_track_frame(store, track_id, frame_start) or assignment_for_track_frame(store, track_id, frame_end) or assignment_for_track_frame(store, track_id, None)
    if not assignment:
        return None, None
    identities = identity_lookup(store)
    identity = identities.get(str(assignment.get("identity_id")))
    return assignment, identity


def apply_identity_to_tracklet_item(item: dict[str, Any], store: dict[str, Any]) -> dict[str, Any]:
    track_id = int(item.get("track_id", -1))
    frame_start = int(item.get("frame_start", 0) or 0)
    frame_end = int(item.get("frame_end", frame_start) or frame_start)
    assignment, identity = assignment_payload(store, track_id, frame_start, frame_end)
    item = dict(item)
    if assignment:
        item["assigned_identity_id"] = str(assignment.get("identity_id"))
        item["assignment_source"] = assignment.get("source")
        item["assignment_confidence"] = safe_float(assignment.get("confidence"))
    else:
        item["assigned_identity_id"] = None
        item["assignment_source"] = None
        item["assignment_confidence"] = None
    item["player_name"] = identity.get("player_name") if identity else None
    item["jersey_number"] = identity.get("jersey_number") if identity else None
    return item


def refresh_summary_identity_fields(summary: dict[str, Any], store: dict[str, Any]) -> dict[str, Any]:
    refreshed = dict(summary)
    refreshed["tracklets"] = [apply_identity_to_tracklet_item(item, store) for item in summary.get("tracklets") or []]
    refreshed["tracklet_count"] = len(refreshed["tracklets"])
    refreshed["identity_refreshed_at"] = utc_now_iso()
    return refreshed

def bbox_preview_from_group(group: pd.DataFrame) -> dict[str, Any]:
    if group.empty:
        return {}
    row = group.iloc[len(group) // 2]
    return {
        "frame_index": safe_int(row.get("frame_index")),
        "time_sec": safe_float(row.get("time_sec")),
        "x1": safe_float(row.get("bbox_x1")),
        "y1": safe_float(row.get("bbox_y1")),
        "x2": safe_float(row.get("bbox_x2")),
        "y2": safe_float(row.get("bbox_y2")),
    }


def warning_flags(group: pd.DataFrame, frame_count: int, avg_confidence: float | None, team_label: str) -> list[str]:
    warnings: list[str] = []
    if frame_count < 15:
        warnings.append("short_track")
    if avg_confidence is not None and avg_confidence < 0.30:
        warnings.append("low_confidence")
    if team_label == "unknown":
        warnings.append("team_unknown")
    frames = sorted(group["frame_index"].dropna().astype(int).unique().tolist())
    if len(frames) >= 2:
        gaps = np.diff(frames)
        if int((gaps > 1).sum()) >= 2 or (len(gaps) and int(gaps.max()) > 10):
            warnings.append("fragmented")
    return warnings


def build_tracklet_items(df: pd.DataFrame, store: dict[str, Any], fps: float) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for track_id, group in df.groupby("track_id"):
        group = group.sort_values("frame_index")
        frames = group["frame_index"].dropna().astype(int).tolist()
        if not frames:
            continue
        frame_start = int(min(frames))
        frame_end = int(max(frames))
        frame_count = int(group["frame_index"].nunique())
        if "time_sec" in group.columns and group["time_sec"].notna().any():
            time_values = pd.to_numeric(group["time_sec"], errors="coerce").dropna()
            duration_sec = float(time_values.max() - time_values.min()) if len(time_values) >= 2 else frame_count / max(1.0, fps)
        else:
            duration_sec = frame_count / max(1.0, fps)
        team_label = mode_label(group.get("team_label", pd.Series(dtype=str)))
        role_label = mode_label(group.get("role_label", pd.Series(dtype=str)))
        avg_confidence = safe_float(pd.to_numeric(group.get("confidence", pd.Series(dtype=float)), errors="coerce").mean())
        avg_target_score = safe_float(pd.to_numeric(group.get("target_score", pd.Series(dtype=float)), errors="coerce").mean())
        assignment, identity = assignment_payload(store, int(track_id), frame_start, frame_end)
        items.append(
            {
                "track_id": int(track_id),
                "tracklet_id": int(track_id),
                "frame_start": frame_start,
                "frame_end": frame_end,
                "frame_count": frame_count,
                "duration_sec": duration_sec,
                "team_label": team_label,
                "role_label": role_label,
                "average_confidence": avg_confidence,
                "average_target_score": avg_target_score,
                "bbox_preview": bbox_preview_from_group(group),
                "assigned_identity_id": str(assignment.get("identity_id")) if assignment else None,
                "assignment_source": assignment.get("source") if assignment else None,
                "assignment_confidence": safe_float(assignment.get("confidence")) if assignment else None,
                "player_name": identity.get("player_name") if identity else None,
                "jersey_number": identity.get("jersey_number") if identity else None,
                "warnings": warning_flags(group, frame_count, avg_confidence, team_label),
            }
        )
    return sorted(items, key=lambda item: (item.get("frame_start") or 0, item.get("track_id") or 0))


def sample_rows_for_tracklet(group: pd.DataFrame, crop_count: int) -> pd.DataFrame:
    group = group.sort_values("frame_index")
    if len(group) <= crop_count:
        return group
    indexes = np.linspace(0, len(group) - 1, max(1, crop_count)).round().astype(int)
    return group.iloc[indexes].drop_duplicates(subset=["frame_index"])


def crop_bbox(frame: np.ndarray, row: pd.Series, padding_ratio: float = 0.08) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1 = float(row.get("bbox_x1"))
    y1 = float(row.get("bbox_y1"))
    x2 = float(row.get("bbox_x2"))
    y2 = float(row.get("bbox_y2"))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = bw * padding_ratio
    pad_y = bh * padding_ratio
    x1 = max(0, int(round(x1 - pad_x)))
    y1 = max(0, int(round(y1 - pad_y)))
    x2 = min(w, int(round(x2 + pad_x)))
    y2 = min(h, int(round(y2 + pad_y)))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2].copy()
    return crop if crop.size else None


def extract_crops_for_tracklet(
    project: dict[str, Any],
    project_dir: Path,
    paths: dict[str, Path],
    track_id: int,
    crop_count: int = 5,
    force: bool = False,
) -> list[dict[str, Any]]:
    import cv2

    track_paths = tracklet_paths(paths)
    source = choose_track_source(paths)
    df = normalize_tracks(read_csv_or_empty(source))
    group = df[df["track_id"] == int(track_id)].copy()
    if group.empty:
        raise AppError(f"track_id が見つかりません: {track_id}")
    video_path = resolve_video_path(project, project_dir)
    if video_path is None or not video_path.exists():
        raise AppError("動画ファイルが見つからないためcropを生成できません。")
    out_dir = track_paths["crops_dir"] / str(int(track_id))
    out_dir.mkdir(parents=True, exist_ok=True)
    if force:
        for old in out_dir.glob("*.jpg"):
            old.unlink(missing_ok=True)
    existing = sorted(out_dir.glob("*.jpg"))
    if existing and not force:
        return [{"path": str(path), "frame_index": safe_int(path.stem.replace("frame_", ""))} for path in existing]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise AppError(f"動画を開けません: {video_path}")
    crops: list[dict[str, Any]] = []
    try:
        for _, row in sample_rows_for_tracklet(group, max(1, crop_count)).iterrows():
            frame_index = int(row["frame_index"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                continue
            crop = crop_bbox(frame, row)
            if crop is None:
                continue
            out_path = out_dir / f"frame_{frame_index:06d}.jpg"
            cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            crops.append({"path": str(out_path), "frame_index": frame_index})
    finally:
        cap.release()
    return crops


def generate_contact_sheet(paths: dict[str, Path], summary: dict[str, Any], force: bool = False) -> Path | None:
    import cv2

    track_paths = tracklet_paths(paths)
    out_path = track_paths["contact_sheet_png"]
    thumbs: list[tuple[dict[str, Any], Path]] = []
    crops_root = track_paths["crops_dir"]
    for item in summary.get("tracklets") or []:
        crop_dir = crops_root / str(int(item.get("track_id")))
        first = next(iter(sorted(crop_dir.glob("*.jpg"))), None)
        if first:
            thumbs.append((item, first))
    if not thumbs:
        return None
    thumb_w, thumb_h, label_h, pad = 128, 176, 72, 18
    cols = min(6, max(1, len(thumbs)))
    rows = int(np.ceil(len(thumbs) / cols))
    sheet = np.full((pad + rows * (thumb_h + label_h + pad), pad + cols * (thumb_w + pad), 3), 30, dtype=np.uint8)
    for idx, (item, image_path) in enumerate(thumbs):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        image = cv2.resize(image, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        row = idx // cols
        col = idx % cols
        x = pad + col * (thumb_w + pad)
        y = pad + row * (thumb_h + label_h + pad)
        warnings = item.get("warnings") or []
        border = (80, 220, 120) if item.get("assigned_identity_id") else (120, 120, 120)
        if warnings:
            border = (0, 200, 255)
        sheet[y : y + thumb_h, x : x + thumb_w] = image
        cv2.rectangle(sheet, (x, y), (x + thumb_w - 1, y + thumb_h - 1), border, 2)
        track_id = int(item.get("track_id"))
        name = str(item.get("player_name") or "Unassigned")
        jersey = str(item.get("jersey_number") or "")
        team = str(item.get("team_label") or "unknown")
        frames = f"{item.get('frame_start')}-{item.get('frame_end')}"
        warning_mark = " !" if warnings else ""
        lines = [
            f"ID {track_id}{warning_mark} {team}",
            f"#{jersey} {name}" if jersey else name,
            f"F {frames}",
        ]
        for line_index, line in enumerate(lines):
            cv2.putText(
                sheet,
                line[:24],
                (x, y + thumb_h + 18 + line_index * 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    return out_path

def build_tracklet_summary(
    project_ref: str,
    run_name: str | None = None,
    crop_count: int = 5,
    generate_images: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    project, project_dir = load_project(project_ref)
    paths = ensure_project_dirs(project_dir, run_name)
    source = choose_track_source(paths)
    if not source.exists():
        raise AppError(f"tracklet入力CSVが見つかりません: {source}")
    df = normalize_tracks(read_csv_or_empty(source))
    if df.empty:
        raise AppError(f"tracklet入力CSVが空です: {source}")
    fps = safe_float(project.get("fps"), 30.0) or 30.0
    store = load_identity_store(paths["cache_dir"])
    items = build_tracklet_items(df, store, fps)
    track_paths = tracklet_paths(paths)
    summary = {
        "version": 1,
        "created_at": utc_now_iso(),
        "project": str(project_ref),
        "run_name": run_name,
        "source_track_file": str(source),
        "tracklet_count": len(items),
        "tracklets": items,
        "outputs": {
            "summary_json": str(track_paths["summary_json"]),
            "contact_sheet_png": str(track_paths["contact_sheet_png"]),
            "crops_dir": str(track_paths["crops_dir"]),
        },
    }
    write_json(track_paths["summary_json"], summary)
    if generate_images:
        for item in items:
            try:
                extract_crops_for_tracklet(project, project_dir, paths, int(item["track_id"]), crop_count=crop_count, force=force)
            except Exception as exc:
                item.setdefault("warnings", []).append(f"crop_failed:{exc}")
        sheet = generate_contact_sheet(paths, summary, force=force)
        if sheet:
            summary["outputs"]["contact_sheet_png"] = str(sheet)
        write_json(track_paths["summary_json"], summary)
    return summary


def load_or_build_tracklet_summary(project_ref: str, run_name: str | None = None, generate_images: bool = False) -> dict[str, Any]:
    _, project_dir = load_project(project_ref)
    paths = ensure_project_dirs(project_dir, run_name)
    summary_path = tracklet_paths(paths)["summary_json"]
    summary = read_json(summary_path)
    if summary and summary.get("tracklets"):
        store = load_identity_store(paths["cache_dir"])
        refreshed = refresh_summary_identity_fields(summary, store)
        write_json(summary_path, refreshed)
        return refreshed
    return build_tracklet_summary(project_ref, run_name=run_name, generate_images=generate_images)

def get_tracklet(summary: dict[str, Any], track_id: int) -> dict[str, Any] | None:
    for item in summary.get("tracklets") or []:
        if int(item.get("track_id", -1)) == int(track_id):
            return item
    return None


def get_tracklet_crops(project_ref: str, run_name: str | None, track_id: int, crop_count: int = 5, force: bool = False) -> list[dict[str, Any]]:
    project, project_dir = load_project(project_ref)
    paths = ensure_project_dirs(project_dir, run_name)
    return extract_crops_for_tracklet(project, project_dir, paths, int(track_id), crop_count=crop_count, force=force)


def get_or_build_contact_sheet(project_ref: str, run_name: str | None, crop_count: int = 5, force: bool = False) -> Path | None:
    project, project_dir = load_project(project_ref)
    paths = ensure_project_dirs(project_dir, run_name)
    summary = build_tracklet_summary(project_ref, run_name=run_name, crop_count=crop_count, generate_images=True, force=force)
    return generate_contact_sheet(paths, summary, force=force)



