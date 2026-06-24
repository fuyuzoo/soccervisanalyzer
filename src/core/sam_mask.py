from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.player_identity import extract_bbox_color_features
from src.utils import AppError, ensure_dir


def normalize_sam_device(device, cuda_available: bool) -> str:
    """Ultralytics向けdevice指定をPyTorch/SAMで使える表記へ変換する。"""
    if device is None:
        device_text = "auto"
    else:
        device_text = str(device).strip().lower()
    if device_text in {"", "auto", "none"}:
        return "cuda" if cuda_available else "cpu"
    if device_text == "cpu":
        return "cpu"
    if device_text == "cuda":
        if not cuda_available:
            raise AppError("CUDAが利用できないため、SAMで device='cuda' は使えません。--device cpu を指定してください。")
        return "cuda"
    if device_text.startswith("cuda:"):
        if not cuda_available:
            raise AppError(f"CUDAが利用できないため、SAMで device='{device_text}' は使えません。--device cpu を指定してください。")
        suffix = device_text.split(":", 1)[1]
        if not suffix.isdigit():
            raise AppError(f"SAM用device指定が不正です: {device}. 例: cpu, cuda, cuda:0, 0")
        return f"cuda:{suffix}"
    if device_text.isdigit():
        if not cuda_available:
            raise AppError(f"CUDAが利用できないため、SAMで device='{device}' は使えません。--device cpu を指定してください。")
        return f"cuda:{device_text}"
    raise AppError(f"SAM用device指定が不正です: {device}. 例: cpu, cuda, cuda:0, 0")


@dataclass
class SamMaskResult:
    mask_available: bool = False
    mask_person_ratio: float = 0.0
    mask_quality_score: float | None = None
    mask_area: float = 0.0
    bbox_area: float = 0.0
    sam_used: bool = False
    sam_model_type: str = ""
    mask: np.ndarray | None = None
    cache_path: str | None = None
    features: dict[str, Any] | None = None


class SamMaskProvider:
    """SAM1のbox promptで人物maskを作り、npz cacheとして再利用するoptional provider。"""

    def __init__(
        self,
        checkpoint: str | Path,
        model_type: str = "vit_b",
        device: str = "auto",
        cache_dir: str | Path = "cache/sam_masks",
        frame_step: int = 1,
        only_low_confidence: bool = False,
        low_confidence_threshold: float = 0.50,
        min_mask_quality: float = 0.60,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.model_type = model_type
        self.requested_device = device
        self.cache_dir = Path(cache_dir)
        self.frame_step = max(1, int(frame_step or 1))
        self.only_low_confidence = bool(only_low_confidence)
        self.low_confidence_threshold = float(low_confidence_threshold)
        self.min_mask_quality = float(min_mask_quality)
        self.predictor = None
        self.device = "cpu"
        self.current_frame_key: int | None = None
        self.current_frame_rgb = None

    def setup(self) -> None:
        try:
            import torch
            from segment_anything import SamPredictor, sam_model_registry
        except ImportError as exc:
            raise AppError(
                "SAM optional依存が未インストールです。\n"
                "SAM mask統合を使う場合は以下を実行してください。\n"
                "  pip install -r requirements-sam.txt\n"
                "SAMなしの通常トラッキングでは --use-sam-mask を外してください。"
            ) from exc
        if not self.checkpoint.exists():
            raise AppError(
                f"SAM checkpointが見つかりません: {self.checkpoint}\n"
                "モデル重みはリポジトリに含めません。Meta公式のSAM1 checkpointを各自でダウンロードし、"
                "--sam-checkpoint で指定してください。"
            )
        self.device = normalize_sam_device(self.requested_device, torch.cuda.is_available())
        try:
            sam = sam_model_registry[self.model_type](checkpoint=str(self.checkpoint))
            sam.to(device=self.device)
            self.predictor = SamPredictor(sam)
        except Exception as exc:
            raise AppError(f"SAMモデルを読み込めませんでした: {exc}") from exc
        ensure_dir(self.cache_dir)

    def should_process(self, frame_index: int, confidence: float | None) -> bool:
        if frame_index % self.frame_step != 0:
            return False
        if self.only_low_confidence and confidence is not None and float(confidence) >= self.low_confidence_threshold:
            return False
        return True

    def extract_for_detection(self, frame, frame_index: int, detection, force: bool = False) -> SamMaskResult:
        x1, y1, x2, y2 = [float(v) for v in detection.bbox]
        bbox_area = float(max(0.0, x2 - x1) * max(0.0, y2 - y1))
        if bbox_area <= 0:
            return SamMaskResult(bbox_area=0.0, sam_model_type=self.model_type)
        if not force and not self.should_process(frame_index, detection.confidence):
            return SamMaskResult(bbox_area=bbox_area, sam_model_type=self.model_type)

        cache_path = self.cache_path(frame_index, detection.track_id, detection.bbox)
        if cache_path.exists():
            return self.load_cached(cache_path, frame, detection.bbox, bbox_area)

        if self.predictor is None:
            self.setup()
        assert self.predictor is not None
        if self.current_frame_key != frame_index:
            self.current_frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.predictor.set_image(self.current_frame_rgb)
            self.current_frame_key = frame_index
        try:
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
            masks, scores, _logits = self.predictor.predict(box=box, multimask_output=True)
        except Exception:
            return SamMaskResult(bbox_area=bbox_area, sam_used=True, sam_model_type=self.model_type)
        if masks is None or len(masks) == 0:
            return SamMaskResult(bbox_area=bbox_area, sam_used=True, sam_model_type=self.model_type)
        best_index = int(np.argmax(scores)) if scores is not None and len(scores) else 0
        mask = masks[best_index].astype(bool)
        score = float(scores[best_index]) if scores is not None and len(scores) else 0.0
        mask_area = float(mask.sum())
        mask_person_ratio = float(mask_area / bbox_area) if bbox_area > 0 else 0.0
        mask_available = bool(score >= self.min_mask_quality and mask_area > 0 and mask_person_ratio > 0.03)
        features = extract_bbox_color_features(frame, detection.bbox, mask=mask, mask_quality_score=score)
        result = SamMaskResult(
            mask_available=mask_available,
            mask_person_ratio=mask_person_ratio,
            mask_quality_score=score,
            mask_area=mask_area,
            bbox_area=bbox_area,
            sam_used=True,
            sam_model_type=self.model_type,
            mask=mask if mask_available else None,
            cache_path=str(cache_path),
            features=features if mask_available else None,
        )
        self.save_cached(cache_path, result, frame_index, detection.track_id, detection.bbox)
        return result

    def cache_path(self, frame_index: int, track_id: int | None, bbox: tuple[float, float, float, float]) -> Path:
        rounded = [round(float(v), 1) for v in bbox]
        raw = json.dumps({"frame": frame_index, "track_id": track_id, "bbox": rounded}, sort_keys=True)
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
        track = "none" if track_id is None else str(track_id)
        return self.cache_dir / f"frame_{frame_index:06d}_track_{track}_{digest}.npz"

    def save_cached(self, path: Path, result: SamMaskResult, frame_index: int, track_id: int | None, bbox) -> None:
        ensure_dir(path.parent)
        metadata = {
            "frame_index": int(frame_index),
            "track_id": track_id,
            "bbox": [float(v) for v in bbox],
            "mask_area": result.mask_area,
            "bbox_area": result.bbox_area,
            "mask_person_ratio": result.mask_person_ratio,
            "mask_quality_score": result.mask_quality_score,
            "mask_available": result.mask_available,
            "sam_model_type": self.model_type,
        }
        mask = result.mask.astype(np.uint8) if result.mask is not None else np.zeros((1, 1), dtype=np.uint8)
        np.savez_compressed(path, mask=mask, metadata=json.dumps(metadata, ensure_ascii=False))

    def load_cached(self, path: Path, frame, bbox, bbox_area: float) -> SamMaskResult:
        try:
            data = np.load(path, allow_pickle=False)
            metadata = json.loads(str(data["metadata"]))
            mask = data["mask"].astype(bool)
            if mask.shape == (1, 1):
                mask = None
        except Exception:
            return SamMaskResult(bbox_area=bbox_area, sam_model_type=self.model_type)
        score = metadata.get("mask_quality_score")
        features = extract_bbox_color_features(frame, bbox, mask=mask, mask_quality_score=score) if mask is not None else None
        return SamMaskResult(
            mask_available=bool(metadata.get("mask_available") and mask is not None),
            mask_person_ratio=float(metadata.get("mask_person_ratio") or 0.0),
            mask_quality_score=float(score) if score is not None else None,
            mask_area=float(metadata.get("mask_area") or 0.0),
            bbox_area=float(metadata.get("bbox_area") or bbox_area),
            sam_used=True,
            sam_model_type=str(metadata.get("sam_model_type") or self.model_type),
            mask=mask,
            cache_path=str(path),
            features=features,
        )
