from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.match_analysis.common import read_csv_or_empty, write_csv, write_json
from src.project.project_io import ensure_project_dirs, load_project, resolve_project_path
from src.reid.reid_extractor import ReIDUnavailableError, TorchreidExtractor, build_merge_candidates, cosine_similarity_matrix, crop_bbox
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="all_tracks.csv / players_tracks_standardized.csv からReID embeddingを抽出します。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="run名")
    parser.add_argument("--model-name", default="osnet_x1_0", help="torchreid model name")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda / cuda:0 / 0")
    parser.add_argument("--max-crops-per-tracklet", type=int, default=8)
    parser.add_argument("--min-confidence", type=float, default=0.05)
    parser.add_argument("--padding-ratio", type=float, default=0.08)
    parser.add_argument("--use-sam-crop", action="store_true", help="将来用: SAM maskで背景を落としたcropをReID入力に使う")
    return parser


def finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else default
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
        raise AppError("動画ファイルが見つかりません。project.json の video_path を確認してください。")
    return video


def normalize_tracks(df: pd.DataFrame, min_confidence: float) -> pd.DataFrame:
    required = {"frame_index", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise AppError(f"ReIDに必要な列が足りません: {missing}")
    out = df.copy()
    out["frame_index"] = pd.to_numeric(out["frame_index"], errors="coerce")
    out["track_id"] = pd.to_numeric(out["track_id"], errors="coerce")
    for col in ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "confidence"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "confidence" in out.columns:
        out = out[(out["confidence"].fillna(1.0) >= float(min_confidence))]
    out = out.dropna(subset=["frame_index", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"])
    out["frame_index"] = out["frame_index"].astype(int)
    out["track_id"] = out["track_id"].astype(int)
    return out.sort_values(["track_id", "frame_index"]).reset_index(drop=True)


def sample_tracklet_rows(df: pd.DataFrame, max_crops_per_tracklet: int) -> dict[int, pd.DataFrame]:
    sampled: dict[int, pd.DataFrame] = {}
    for track_id, group in df.groupby("track_id"):
        group = group.sort_values("frame_index")
        if len(group) <= max_crops_per_tracklet:
            sampled[int(track_id)] = group
            continue
        indexes = np.linspace(0, len(group) - 1, max_crops_per_tracklet).round().astype(int)
        sampled[int(track_id)] = group.iloc[indexes].drop_duplicates(subset=["frame_index"])
    return sampled


def make_contact_sheet(crops: dict[int, list[np.ndarray]], output_path: Path, thumb_w: int = 96, thumb_h: int = 192) -> None:
    if not crops:
        return
    import cv2

    track_ids = sorted(crops.keys())
    cols = min(6, max(1, len(track_ids)))
    rows = int(np.ceil(len(track_ids) / cols))
    pad = 18
    label_h = 28
    sheet = np.full((rows * (thumb_h + label_h + pad) + pad, cols * (thumb_w + pad) + pad, 3), 32, dtype=np.uint8)
    for idx, track_id in enumerate(track_ids):
        row = idx // cols
        col = idx % cols
        x = pad + col * (thumb_w + pad)
        y = pad + row * (thumb_h + label_h + pad)
        crop = crops[track_id][0]
        thumb = cv2.resize(crop, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        sheet[y : y + thumb_h, x : x + thumb_w] = thumb
        cv2.putText(sheet, f"track {track_id}", (x, y + thumb_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)


def save_similarity_plot(track_ids: list[int], matrix: np.ndarray, output_path: Path) -> None:
    if matrix.size == 0:
        return
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6, len(track_ids) * 0.45), max(5, len(track_ids) * 0.45)))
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
        raise AppError(f"ReID入力CSVが見つかりません: {tracks_csv}")
    video_path = resolve_video(project, project_dir)
    tracks = normalize_tracks(read_csv_or_empty(tracks_csv), args.min_confidence)
    if tracks.empty:
        raise AppError("ReID対象のtrackletがありません。all_tracks.csv / players_tracks_standardized.csv を確認してください。")

    extractor = TorchreidExtractor(model_name=args.model_name, device=args.device)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise AppError(f"動画を読み込めません: {video_path}")

    sampled = sample_tracklet_rows(tracks, max(1, int(args.max_crops_per_tracklet)))
    embeddings: list[np.ndarray] = []
    track_ids: list[int] = []
    feature_rows: list[dict[str, Any]] = []
    contact_crops: dict[int, list[np.ndarray]] = {}
    metadata: dict[int, dict[str, Any]] = {}

    for track_id, rows in sampled.items():
        crop_embeddings: list[np.ndarray] = []
        crops_for_sheet: list[np.ndarray] = []
        for _, row in rows.iterrows():
            frame_index = int(row["frame_index"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                continue
            bbox = (row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"])
            crop = crop_bbox(frame, bbox, padding_ratio=float(args.padding_ratio))
            if crop is None:
                continue
            if args.use_sam_crop:
                # SAM cropは将来の拡張ポイント。現時点では既存SAM診断出力を追跡判断に使わず、bbox cropへフォールバックします。
                pass
            try:
                crop_embeddings.append(extractor.extract_embedding(crop))
                crops_for_sheet.append(crop)
            except Exception:
                continue
        if not crop_embeddings:
            continue
        mean_embedding = np.mean(np.vstack(crop_embeddings), axis=0).astype(np.float32)
        mean_embedding = mean_embedding / max(1e-12, float(np.linalg.norm(mean_embedding)))
        track_ids.append(int(track_id))
        embeddings.append(mean_embedding)
        group = tracks[tracks["track_id"] == track_id].sort_values("frame_index")
        first = group.iloc[0]
        last = group.iloc[-1]
        meta = {
            "first_frame": int(first["frame_index"]),
            "last_frame": int(last["frame_index"]),
            "first_x": finite_float(first.get("pitch_x_m", first.get("foot_x_px", first.get("foot_x", np.nan)))),
            "first_y": finite_float(first.get("pitch_y_m", first.get("foot_y_px", first.get("foot_y", np.nan)))),
            "last_x": finite_float(last.get("pitch_x_m", last.get("foot_x_px", last.get("foot_x", np.nan)))),
            "last_y": finite_float(last.get("pitch_y_m", last.get("foot_y_px", last.get("foot_y", np.nan)))),
        }
        metadata[int(track_id)] = meta
        feature_rows.append(
            {
                "track_id": int(track_id),
                "crop_count": int(len(crop_embeddings)),
                "first_frame": meta["first_frame"],
                "last_frame": meta["last_frame"],
                "duration_frames": int(meta["last_frame"] - meta["first_frame"] + 1),
                "mean_confidence": finite_float(group.get("confidence", pd.Series(dtype=float)).mean(), 0.0),
                "source_track_file": str(tracks_csv),
                "use_sam_crop": bool(args.use_sam_crop),
            }
        )
        if crops_for_sheet:
            contact_crops[int(track_id)] = crops_for_sheet[:1]
    cap.release()

    if not embeddings:
        raise AppError("ReID embeddingを抽出できませんでした。bboxや動画フレームを確認してください。")

    embedding_arr = np.vstack(embeddings).astype(np.float32)
    matrix = cosine_similarity_matrix(embedding_arr)
    candidates = build_merge_candidates(track_ids, embedding_arr, metadata=metadata)

    paths["cache_dir"].mkdir(parents=True, exist_ok=True)
    paths["outputs_dir"].mkdir(parents=True, exist_ok=True)
    embeddings_path = paths["cache_dir"] / "reid_embeddings.npz"
    features_csv = paths["cache_dir"] / "reid_tracklet_features.csv"
    report_json = paths["outputs_dir"] / "reid_similarity_report.json"
    matrix_png = paths["outputs_dir"] / "reid_similarity_matrix.png"
    contact_sheet_png = paths["outputs_dir"] / "tracklet_contact_sheet.png"

    np.savez_compressed(embeddings_path, track_ids=np.asarray(track_ids, dtype=np.int32), embeddings=embedding_arr)
    write_csv(features_csv, pd.DataFrame(feature_rows))
    save_similarity_plot(track_ids, matrix, matrix_png)
    make_contact_sheet(contact_crops, contact_sheet_png)

    report = {
        "source_track_file": str(tracks_csv),
        "video_path": str(video_path),
        "model_name": args.model_name,
        "device": extractor.device_name,
        "use_sam_crop": bool(args.use_sam_crop),
        "tracklet_count": int(len(track_ids)),
        "embedding_dim": int(embedding_arr.shape[1]),
        "merge_candidates": candidates,
        "outputs": {
            "embeddings_npz": str(embeddings_path),
            "features_csv": str(features_csv),
            "similarity_report_json": str(report_json),
            "similarity_matrix_png": str(matrix_png),
            "tracklet_contact_sheet_png": str(contact_sheet_png),
        },
    }
    write_json(report_json, report)
    return report


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(f"ReID embeddings saved: tracklets={report['tracklet_count']} candidates={len(report['merge_candidates'])}")
        return 0
    except ReIDUnavailableError as exc:
        print_error(str(exc))
        return 2
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"ReID抽出に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
