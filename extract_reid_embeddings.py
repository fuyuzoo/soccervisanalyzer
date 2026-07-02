from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.backend.tracklet_service import load_or_build_tracklet_summary
from src.match_analysis.common import read_csv_or_empty, write_csv, write_json
from src.project.project_io import ensure_project_dirs, load_project, resolve_project_path
from src.reid.reid_extractor import (
    ReIDUnavailableError,
    build_merge_candidates,
    cosine_similarity_matrix,
    create_reid_extractor,
    crop_bbox,
)
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract ReID/appearance embeddings from tracklets and generate manual merge candidates.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> or project.json")
    parser.add_argument("--run-name", help="Run name")
    parser.add_argument("--method", choices=["auto", "fallback", "torchreid"], default="auto")
    parser.add_argument("--model-name", default="osnet_x1_0", help="torchreid model name")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda / cuda:0 / 0")
    parser.add_argument("--max-crops-per-tracklet", type=int, default=5)
    parser.add_argument("--min-tracklet-frames", type=int, default=10)
    parser.add_argument("--min-confidence", type=float, default=0.05)
    parser.add_argument("--padding-ratio", type=float, default=0.08)
    parser.add_argument("--similarity-threshold", type=float, default=0.75)
    parser.add_argument("--max-candidates", type=int, default=200)
    parser.add_argument("--use-sam-crop", action="store_true", help="Reserved for SAM-assisted crop masking. Current fallback uses bbox crop.")
    return parser


def finite_float(value: Any, default: float | None = None) -> float | None:
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except Exception:
        return default


def finite_int(value: Any, default: int | None = None) -> int | None:
    try:
        if value is None or str(value).lower() == "nan":
            return default
        return int(float(value))
    except Exception:
        return default


def choose_tracks_csv(paths: dict[str, Path]) -> Path:
    if paths["players_tracks_standardized_csv"].exists():
        return paths["players_tracks_standardized_csv"]
    return paths["all_tracks_csv"]


def resolve_video(project: dict[str, Any], project_dir: Path) -> Path:
    video = resolve_project_path(project_dir, project.get("video_path"))
    if video is None or not video.exists():
        original = project.get("original_video_path")
        if original:
            video = Path(original)
    if video is None or not video.exists():
        raise AppError("Video file was not found. Check project.json video_path/original_video_path.")
    return video


def normalize_tracks(df: pd.DataFrame, min_confidence: float) -> pd.DataFrame:
    required = {"frame_index", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise AppError(f"Missing required columns for ReID extraction: {missing}")
    out = df.copy()
    for col in [
        "frame_index",
        "time_sec",
        "track_id",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "confidence",
        "target_score",
        "pitch_x_m",
        "pitch_y_m",
        "foot_x_px",
        "foot_y_px",
        "foot_x",
        "foot_y",
    ]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "confidence" in out.columns:
        out = out[out["confidence"].fillna(1.0) >= float(min_confidence)]
    out = out.dropna(subset=["frame_index", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"])
    out["frame_index"] = out["frame_index"].astype(int)
    out["track_id"] = out["track_id"].astype(int)
    if "team_label" not in out.columns:
        out["team_label"] = "unknown"
    if "role_label" not in out.columns:
        out["role_label"] = "unknown"
    return out.sort_values(["track_id", "frame_index"]).reset_index(drop=True)


def sample_tracklet_rows(group: pd.DataFrame, max_crops_per_tracklet: int) -> pd.DataFrame:
    group = group.sort_values("frame_index")
    if len(group) <= max_crops_per_tracklet:
        return group
    indexes = np.linspace(0, len(group) - 1, max(1, max_crops_per_tracklet)).round().astype(int)
    return group.iloc[indexes].drop_duplicates(subset=["frame_index"])


def mode_label(series: pd.Series, default: str = "unknown") -> str:
    values = series.dropna().astype(str)
    values = values[values.str.len() > 0]
    if values.empty:
        return default
    mode = values.mode()
    return str(mode.iloc[0]) if not mode.empty else default


def tracklet_by_id(summary: dict[str, Any]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for item in summary.get("tracklets") or []:
        track_id = finite_int(item.get("track_id"))
        if track_id is not None:
            result[int(track_id)] = item
    return result


def preview_path(crops: list[dict[str, Any]]) -> str | None:
    for item in crops:
        path = item.get("path")
        if path:
            return str(path)
    return None


def bbox_is_usable(row: pd.Series, min_width: int = 6, min_height: int = 12) -> bool:
    width = finite_float(row.get("bbox_x2"), 0.0) - finite_float(row.get("bbox_x1"), 0.0)
    height = finite_float(row.get("bbox_y2"), 0.0) - finite_float(row.get("bbox_y1"), 0.0)
    return bool(width >= min_width and height >= min_height)


def point_from_row(row: pd.Series, suffix: str) -> tuple[float | None, float | None]:
    if suffix == "m":
        return finite_float(row.get("pitch_x_m")), finite_float(row.get("pitch_y_m"))
    x = finite_float(row.get("foot_x_px", row.get("foot_x")))
    y = finite_float(row.get("foot_y_px", row.get("foot_y")))
    return x, y


def save_similarity_plot(track_ids: list[int], matrix: np.ndarray, output_path: Path) -> None:
    if matrix.size == 0:
        return
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6, len(track_ids) * 0.42), max(5, len(track_ids) * 0.42)))
    im = ax.imshow(matrix, vmin=-1.0, vmax=1.0, cmap="viridis")
    ax.set_title("ReID Tracklet Similarity")
    ax.set_xlabel("track_id")
    ax.set_ylabel("track_id")
    ax.set_xticks(range(len(track_ids)))
    ax.set_yticks(range(len(track_ids)))
    ax.set_xticklabels([str(v) for v in track_ids], rotation=90, fontsize=7)
    ax.set_yticklabels([str(v) for v in track_ids], fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import cv2

    project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    tracks_csv = choose_tracks_csv(paths)
    if not tracks_csv.exists():
        raise AppError(f"ReID input CSV was not found: {tracks_csv}")
    video_path = resolve_video(project, project_dir)
    tracks = normalize_tracks(read_csv_or_empty(tracks_csv), args.min_confidence)
    if tracks.empty:
        raise AppError("No tracklets are available for ReID extraction.")

    try:
        tracklet_summary = load_or_build_tracklet_summary(args.project, run_name=args.run_name, generate_images=False)
    except Exception:
        tracklet_summary = {"tracklets": []}
    summary_by_track = tracklet_by_id(tracklet_summary)

    extractor = create_reid_extractor(method=args.method, model_name=args.model_name, device=args.device)
    method_name = getattr(extractor, "method_name", args.method)
    device_name = getattr(extractor, "device_name", "cpu")

    crops_root = paths["outputs_dir"] / "reid_crops"
    crops_root.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise AppError(f"Could not open video: {video_path}")

    embeddings: list[np.ndarray] = []
    track_ids: list[int] = []
    feature_rows: list[dict[str, Any]] = []
    metadata: dict[int, dict[str, Any]] = {}
    skipped: list[dict[str, Any]] = []

    try:
        for track_id, group in tracks.groupby("track_id"):
            track_id = int(track_id)
            group = group.sort_values("frame_index")
            frame_count = int(group["frame_index"].nunique())
            if frame_count < int(args.min_tracklet_frames):
                skipped.append({"track_id": track_id, "reason": "short_track", "frame_count": frame_count})
                continue
            crop_dir = crops_root / str(track_id)
            crop_dir.mkdir(parents=True, exist_ok=True)
            crop_embeddings: list[np.ndarray] = []
            crop_records: list[dict[str, Any]] = []
            for _, row in sample_tracklet_rows(group, max(1, int(args.max_crops_per_tracklet))).iterrows():
                if not bbox_is_usable(row):
                    continue
                frame_index = int(row["frame_index"])
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                bbox = (row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"])
                crop = crop_bbox(frame, bbox, padding_ratio=float(args.padding_ratio))
                if crop is None or crop.size == 0:
                    continue
                # SAM-assisted crop masking is intentionally not used for tracking decisions.
                # This hook is reserved for later crop-quality experiments.
                out_path = crop_dir / f"frame_{frame_index:06d}.jpg"
                cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                try:
                    crop_embeddings.append(extractor.extract_embedding(crop))
                    crop_records.append({"path": str(out_path), "frame_index": frame_index})
                except Exception as exc:
                    skipped.append({"track_id": track_id, "frame_index": frame_index, "reason": f"embedding_failed:{exc}"})
            if not crop_embeddings:
                skipped.append({"track_id": track_id, "reason": "no_valid_crops", "frame_count": frame_count})
                continue
            mean_embedding = np.mean(np.vstack(crop_embeddings), axis=0).astype(np.float32)
            norm = float(np.linalg.norm(mean_embedding))
            if not np.isfinite(norm) or norm <= 1e-12:
                skipped.append({"track_id": track_id, "reason": "zero_embedding", "frame_count": frame_count})
                continue
            mean_embedding = (mean_embedding / norm).astype(np.float32)
            first = group.iloc[0]
            last = group.iloc[-1]
            first_x_px, first_y_px = point_from_row(first, "px")
            last_x_px, last_y_px = point_from_row(last, "px")
            first_x_m, first_y_m = point_from_row(first, "m")
            last_x_m, last_y_m = point_from_row(last, "m")
            summary_item = summary_by_track.get(track_id, {})
            team_label = str(summary_item.get("team_label") or mode_label(group.get("team_label", pd.Series(dtype=str))))
            role_label = str(summary_item.get("role_label") or mode_label(group.get("role_label", pd.Series(dtype=str))))
            crop_preview = preview_path(crop_records)
            crop_previews = [str(item.get("path")) for item in crop_records if item.get("path")][:3]
            average_confidence = finite_float(group.get("confidence", pd.Series(dtype=float)).mean(), 0.0)
            average_target_score = finite_float(group.get("target_score", pd.Series(dtype=float)).mean(), 0.0)
            meta = {
                "first_frame": int(first["frame_index"]),
                "last_frame": int(last["frame_index"]),
                "frame_count": frame_count,
                "first_x_px": first_x_px,
                "first_y_px": first_y_px,
                "last_x_px": last_x_px,
                "last_y_px": last_y_px,
                "first_x_m": first_x_m,
                "first_y_m": first_y_m,
                "last_x_m": last_x_m,
                "last_y_m": last_y_m,
                "team_label": team_label,
                "role_label": role_label,
                "warnings": summary_item.get("warnings") or [],
                "crop_preview": crop_preview,
                "crop_previews": crop_previews,
                "assigned_identity_id": summary_item.get("assigned_identity_id"),
                "player_name": summary_item.get("player_name"),
                "jersey_number": summary_item.get("jersey_number"),
                "average_confidence": average_confidence,
                "average_target_score": average_target_score,
            }
            metadata[track_id] = meta
            track_ids.append(track_id)
            embeddings.append(mean_embedding)
            feature_rows.append(
                {
                    "track_id": track_id,
                    "method": method_name,
                    "crop_count": int(len(crop_embeddings)),
                    "frame_start": meta["first_frame"],
                    "frame_end": meta["last_frame"],
                    "duration_frames": int(meta["last_frame"] - meta["first_frame"] + 1),
                    "team_label": team_label,
                    "role_label": role_label,
                    "average_confidence": average_confidence,
                    "average_target_score": average_target_score,
                    "crop_preview": crop_preview,
                    "crop_previews": json.dumps(crop_previews, ensure_ascii=False),
                    "assigned_identity_id": summary_item.get("assigned_identity_id"),
                    "source_track_file": str(tracks_csv),
                    "use_sam_crop": bool(args.use_sam_crop),
                }
            )
    finally:
        cap.release()

    if not embeddings:
        raise AppError("No ReID embeddings could be extracted. Check bbox size, video path, and min-tracklet-frames.")

    embedding_arr = np.vstack(embeddings).astype(np.float32)
    matrix = cosine_similarity_matrix(embedding_arr)
    candidates = build_merge_candidates(
        track_ids,
        embedding_arr,
        metadata=metadata,
        possible_threshold=float(args.similarity_threshold),
        likely_threshold=min(0.98, max(float(args.similarity_threshold) + 0.10, 0.86)),
        max_candidates=int(args.max_candidates),
    )

    cache_dir = paths["cache_dir"]
    outputs_dir = paths["outputs_dir"]
    embeddings_path = cache_dir / "reid_embeddings.npz"
    features_csv = cache_dir / "reid_tracklet_features.csv"
    report_json = outputs_dir / "reid_similarity_report.json"
    matrix_png = outputs_dir / "reid_similarity_matrix.png"
    candidates_json = outputs_dir / "reid_merge_candidates.json"

    cache_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        embeddings_path,
        track_ids=np.asarray(track_ids, dtype=np.int32),
        embeddings=embedding_arr,
        method=np.asarray([method_name]),
    )
    write_csv(features_csv, pd.DataFrame(feature_rows))
    save_similarity_plot(track_ids, matrix, matrix_png)
    candidate_payload = {
        "method": method_name,
        "candidate_count": int(len(candidates)),
        "candidates": candidates,
        "similarity_threshold": float(args.similarity_threshold),
        "report_path": str(report_json),
        "matrix_path": str(matrix_png),
        "crops_dir": str(crops_root),
    }
    write_json(candidates_json, candidate_payload)

    report = {
        "version": 1,
        "source_track_file": str(tracks_csv),
        "video_path": str(video_path),
        "method": method_name,
        "requested_method": args.method,
        "model_name": args.model_name if method_name == "torchreid_osnet" else "fallback_color_histogram",
        "device": device_name,
        "use_sam_crop": bool(args.use_sam_crop),
        "tracklet_count": int(len(track_ids)),
        "skipped_count": int(len(skipped)),
        "embedding_dim": int(embedding_arr.shape[1]),
        "similarity_threshold": float(args.similarity_threshold),
        "merge_candidate_count": int(len(candidates)),
        "merge_candidates": candidates,
        "skipped": skipped[:300],
        "outputs": {
            "embeddings_npz": str(embeddings_path),
            "features_csv": str(features_csv),
            "similarity_report_json": str(report_json),
            "similarity_matrix_png": str(matrix_png),
            "merge_candidates_json": str(candidates_json),
            "reid_crops_dir": str(crops_root),
        },
    }
    write_json(report_json, report)
    return report


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(
            f"ReID embeddings saved: method={report['method']} tracklets={report['tracklet_count']} candidates={report['merge_candidate_count']}"
        )
        return 0
    except ReIDUnavailableError as exc:
        print_error(str(exc))
        return 2
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"ReID extraction failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
