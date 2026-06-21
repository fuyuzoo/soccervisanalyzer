from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.project_io import ensure_project_dirs, load_project, resolve_project_path
from src.utils import AppError, configure_utf8_stdio, print_error, print_info, save_json


DEFAULT_SAM_CHECKPOINT = Path("checkpoints") / "sam_vit_b_01ec64.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLO/BoT-SORTのbboxをSAM1のbox promptに渡し、bbox色特徴と人物マスク内色特徴を比較する実験スクリプト",
    )
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="runs/<run-name>/cache/all_tracks.csv を使う。未指定ならproject直下")
    parser.add_argument("--frame", type=int, required=True, help="検証するframe_index")
    parser.add_argument("--sam-checkpoint", default=str(DEFAULT_SAM_CHECKPOINT), help="SAM1 checkpoint (.pth) のパス")
    parser.add_argument("--sam-model-type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"], help="SAM1 model type")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="SAM推論デバイス")
    parser.add_argument("--max-boxes", type=int, default=30, help="1フレームで処理するbbox数の上限")
    return parser.parse_args()


def require_sam_optional_dependency():
    try:
        import torch
        from segment_anything import SamPredictor, sam_model_registry
    except ImportError as exc:
        raise AppError(
            "SAM optional依存が未インストールです。\n"
            "SAM検証を行う場合は、別ブランチ/別環境で以下を実行してください。\n"
            "  pip install -r requirements-sam.txt\n"
            "また、SAM checkpoint (.pth) は各自でダウンロードして --sam-checkpoint で指定してください。"
        ) from exc
    return torch, SamPredictor, sam_model_registry


def resolve_device(torch_module, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch_module.cuda.is_available():
        raise AppError("CUDAが利用できません。--device cpu を指定するか、PyTorch/CUDA環境を確認してください。")
    return requested


def build_sam_predictor(checkpoint: Path, model_type: str, device: str):
    torch, SamPredictor, sam_model_registry = require_sam_optional_dependency()
    if not checkpoint.exists():
        raise AppError(
            f"SAM checkpointが見つかりません: {checkpoint}\n"
            "モデル重みはリポジトリに含めません。Meta公式のSAM1 checkpointを各自でダウンロードし、"
            "--sam-checkpoint で指定してください。"
        )
    resolved_device = resolve_device(torch, device)
    try:
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
        sam.to(device=resolved_device)
        predictor = SamPredictor(sam)
    except Exception as exc:
        raise AppError(f"SAMモデルを読み込めませんでした: {exc}") from exc
    return predictor, resolved_device


def load_video_frame(video_path: Path, frame_index: int):
    if not video_path.exists():
        raise AppError(f"動画ファイルが見つかりません: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise AppError(f"動画を読み込めません: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_index < 0:
        cap.release()
        raise AppError("--frame は0以上で指定してください。")
    if total_frames > 0 and frame_index >= total_frames:
        cap.release()
        raise AppError(f"指定frameが動画範囲外です: frame={frame_index}, total_frames={total_frames}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame.shape[1] if ok else 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame.shape[0] if ok else 0)
    cap.release()
    if not ok or frame is None:
        raise AppError(f"指定frameを読み込めませんでした: {frame_index}")
    return frame, {"fps": fps, "frame_width": width, "frame_height": height, "total_frames": total_frames}


def parse_bbox(row: pd.Series) -> tuple[float, float, float, float] | None:
    columns = ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    if all(column in row and pd.notna(row[column]) for column in columns):
        return tuple(float(row[column]) for column in columns)  # type: ignore[return-value]
    if "bbox" in row and pd.notna(row["bbox"]):
        try:
            value = json.loads(str(row["bbox"]))
            if isinstance(value, list) and len(value) >= 4:
                return tuple(float(v) for v in value[:4])  # type: ignore[return-value]
        except Exception:
            return None
    return None


def clip_bbox(bbox: tuple[float, float, float, float], frame_shape) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height, y2))
    return x1, y1, x2, y2


def crop_bbox(frame, bbox: tuple[float, float, float, float]):
    x1, y1, x2, y2 = clip_bbox(bbox, frame.shape)
    if x2 <= x1 or y2 <= y1:
        return frame[0:0, 0:0]
    return frame[y1:y2, x1:x2]


def hsv_histogram(image, mask=None) -> list[float]:
    if image.size == 0:
        return [0.0] * (18 * 16)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    valid_mask = cv2.inRange(hsv, (0, 20, 25), (179, 255, 255))
    if mask is not None:
        mask_uint8 = (mask.astype(np.uint8) * 255) if mask.dtype != np.uint8 else mask
        if mask_uint8.shape[:2] != valid_mask.shape[:2]:
            mask_uint8 = cv2.resize(mask_uint8, (valid_mask.shape[1], valid_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        valid_mask = cv2.bitwise_and(valid_mask, mask_uint8)
    hist = cv2.calcHist([hsv], [0, 1], valid_mask, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
    return [float(v) for v in hist.flatten()]


def dominant_hsv(image, mask=None, k: int = 3) -> list[dict[str, Any]]:
    if image.size == 0:
        return []
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    valid = cv2.inRange(hsv, (0, 25, 30), (179, 255, 255))
    if mask is not None:
        mask_uint8 = (mask.astype(np.uint8) * 255) if mask.dtype != np.uint8 else mask
        if mask_uint8.shape[:2] != valid.shape[:2]:
            mask_uint8 = cv2.resize(mask_uint8, (valid.shape[1], valid.shape[0]), interpolation=cv2.INTER_NEAREST)
        valid = cv2.bitwise_and(valid, mask_uint8)
    pixels = hsv[valid > 0].reshape(-1, 3)
    if len(pixels) == 0:
        return []
    if len(pixels) > 5000:
        pixels = pixels[:: max(1, len(pixels) // 5000)]
    pixels32 = np.float32(pixels)
    clusters = min(k, len(pixels32))
    if clusters <= 1:
        center = pixels32.mean(axis=0)
        return [{"hsv": [float(v) for v in center], "ratio": 1.0}]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _compactness, labels, centers = cv2.kmeans(pixels32, clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=clusters)
    total = float(counts.sum()) or 1.0
    order = np.argsort(counts)[::-1]
    return [{"hsv": [float(v) for v in centers[index]], "ratio": float(counts[index] / total)} for index in order]


def hsv_to_bgr_color(hsv_info: list[dict[str, Any]]) -> tuple[int, int, int]:
    if not hsv_info:
        return 128, 128, 128
    hsv = hsv_info[0].get("hsv") or [0, 0, 128]
    pixel = np.uint8([[[int(hsv[0]), int(hsv[1]), int(hsv[2])]]])
    bgr = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def select_tracks_for_frame(all_tracks_path: Path, frame_index: int, max_boxes: int) -> pd.DataFrame:
    if not all_tracks_path.exists():
        raise AppError(f"all_tracks.csv が見つかりません: {all_tracks_path}\n先にrun_tracker.pyを実行してください。")
    df = pd.read_csv(all_tracks_path)
    if "frame_index" not in df:
        raise AppError(f"all_tracks.csv に frame_index 列がありません: {all_tracks_path}")
    frame_df = df[pd.to_numeric(df["frame_index"], errors="coerce") == frame_index].copy()
    if frame_df.empty:
        raise AppError(f"指定frameの人物bboxが見つかりません: frame={frame_index}")
    frame_df["_bbox"] = frame_df.apply(parse_bbox, axis=1)
    frame_df = frame_df[frame_df["_bbox"].notna()].copy()
    if "confidence" in frame_df:
        frame_df["_confidence_sort"] = pd.to_numeric(frame_df["confidence"], errors="coerce").fillna(0.0)
        frame_df = frame_df.sort_values("_confidence_sort", ascending=False)
    return frame_df.head(max_boxes)


def predict_mask_for_bbox(predictor, bbox: tuple[float, float, float, float]):
    box = np.array(bbox, dtype=np.float32)
    masks, scores, _logits = predictor.predict(box=box, multimask_output=True)
    if masks is None or len(masks) == 0:
        return None, 0.0
    best_index = int(np.argmax(scores)) if scores is not None and len(scores) else 0
    return masks[best_index].astype(bool), float(scores[best_index]) if scores is not None and len(scores) else 0.0


def analyze_track_row(frame, frame_rgb, predictor, row: pd.Series) -> dict[str, Any]:
    bbox = parse_bbox(row)
    if bbox is None:
        raise AppError("bboxを解釈できない行がありました。")
    crop = crop_bbox(frame, bbox)
    x1, y1, x2, y2 = clip_bbox(bbox, frame.shape)
    bbox_area = float(max(0, x2 - x1) * max(0, y2 - y1))
    mask, score = predict_mask_for_bbox(predictor, bbox)
    mask_available = mask is not None and bool(mask.any())
    crop_mask = mask[y1:y2, x1:x2] if mask_available else None
    mask_area = float(crop_mask.sum()) if crop_mask is not None else 0.0
    return {
        "frame_index": int(row.get("frame_index")),
        "track_id": row.get("track_id"),
        "bbox_x1": float(bbox[0]),
        "bbox_y1": float(bbox[1]),
        "bbox_x2": float(bbox[2]),
        "bbox_y2": float(bbox[3]),
        "confidence": float(row.get("confidence")) if pd.notna(row.get("confidence")) else None,
        "role_label": row.get("role_label") if "role_label" in row else None,
        "team_label": row.get("team_label") if "team_label" in row else None,
        "bbox_area": bbox_area,
        "mask_area": mask_area,
        "mask_person_ratio": float(mask_area / bbox_area) if bbox_area > 0 else 0.0,
        "mask_available": bool(mask_available),
        "mask_quality_score": float(score),
        "bbox_color_hist": hsv_histogram(crop),
        "mask_color_hist": hsv_histogram(crop, crop_mask) if crop_mask is not None else [0.0] * (18 * 16),
        "bbox_dominant_hsv": dominant_hsv(crop),
        "mask_dominant_hsv": dominant_hsv(crop, crop_mask) if crop_mask is not None else [],
        "_mask": mask,
    }


def draw_preview(frame, results: list[dict[str, Any]], output_path: Path) -> None:
    preview = frame.copy()
    overlay = preview.copy()
    for result in results:
        mask = result.get("_mask")
        if mask is not None and result["mask_available"]:
            overlay[mask.astype(bool)] = (0, 180, 255)
    preview = cv2.addWeighted(overlay, 0.35, preview, 0.65, 0)

    for index, result in enumerate(results):
        x1, y1, x2, y2 = [int(round(result[key])) for key in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 255), 2)
        label = f"id={result.get('track_id')} mask={result['mask_person_ratio']:.2f}"
        cv2.putText(preview, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        swatch_y = min(preview.shape[0] - 24, y2 + 6)
        swatch_x = max(0, min(preview.shape[1] - 76, x1))
        bbox_color = hsv_to_bgr_color(result["bbox_dominant_hsv"])
        mask_color = hsv_to_bgr_color(result["mask_dominant_hsv"])
        cv2.rectangle(preview, (swatch_x, swatch_y), (swatch_x + 30, swatch_y + 18), bbox_color, -1)
        cv2.rectangle(preview, (swatch_x + 38, swatch_y), (swatch_x + 68, swatch_y + 18), mask_color, -1)
        cv2.putText(preview, "B", (swatch_x + 9, swatch_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(preview, "M", (swatch_x + 47, swatch_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        if index == 0:
            cv2.putText(preview, "B=bbox dominant / M=mask dominant", (10, preview.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), preview)


def json_for_csv(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    return value


def save_features_csv(results: list[dict[str, Any]], output_path: Path) -> None:
    rows = []
    for result in results:
        row = {key: value for key, value in result.items() if key != "_mask"}
        for key in ("bbox_color_hist", "mask_color_hist", "bbox_dominant_hsv", "mask_dominant_hsv"):
            row[key] = json_for_csv(row[key])
        rows.append(row)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8")


def run_experiment(args: argparse.Namespace) -> None:
    project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, run_name=args.run_name)
    all_tracks_path = paths["all_tracks_csv"]
    frame_df = select_tracks_for_frame(all_tracks_path, args.frame, args.max_boxes)

    video_path = resolve_project_path(project_dir, project.get("video_path"))
    if video_path is None:
        raise AppError("project.json に video_path がありません。")
    frame, video_info = load_video_frame(video_path, args.frame)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    predictor, resolved_device = build_sam_predictor(Path(args.sam_checkpoint), args.sam_model_type, args.device)
    predictor.set_image(frame_rgb)

    results = [analyze_track_row(frame, frame_rgb, predictor, row) for _, row in frame_df.iterrows()]

    preview_path = paths["outputs_dir"] / "sam_mask_preview.png"
    features_path = paths["cache_dir"] / "sam_mask_features.csv"
    report_path = paths["cache_dir"] / "sam_mask_report.json"
    draw_preview(frame, results, preview_path)
    save_features_csv(results, features_path)

    report_results = []
    for result in results:
        item = {key: value for key, value in result.items() if key not in {"_mask", "bbox_color_hist", "mask_color_hist"}}
        item = to_jsonable(item)
        report_results.append(item)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project": str(project_dir),
        "run_name": args.run_name,
        "frame_index": int(args.frame),
        "video_path": str(video_path),
        "all_tracks_csv": str(all_tracks_path),
        "sam_model_type": args.sam_model_type,
        "sam_checkpoint": str(Path(args.sam_checkpoint)),
        "device": resolved_device,
        "video_info": video_info,
        "processed_box_count": len(results),
        "outputs": {
            "sam_mask_preview_png": str(preview_path),
            "sam_mask_features_csv": str(features_path),
            "sam_mask_report_json": str(report_path),
        },
        "results": report_results,
    }
    save_json(report_path, report)

    print_info(f"SAM mask preview: {preview_path}")
    print_info(f"SAM mask features: {features_path}")
    print_info(f"SAM mask report: {report_path}")
    print_info(f"処理bbox数: {len(results)}")


def main() -> int:
    configure_utf8_stdio()
    args = parse_args()
    try:
        run_experiment(args)
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
