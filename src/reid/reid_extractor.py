from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class ReIDUnavailableError(RuntimeError):
    """Raised when optional ReID dependencies are not installed."""


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        return arr
    return arr / norm


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    normalized = np.vstack([normalize_vector(row) for row in np.asarray(embeddings, dtype=np.float32)])
    return np.clip(normalized @ normalized.T, -1.0, 1.0)


def crop_bbox(frame: np.ndarray, bbox: tuple[float, float, float, float], padding_ratio: float = 0.08) -> np.ndarray | None:
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = bw * float(padding_ratio)
    pad_y = bh * float(padding_ratio)
    x1 = max(0, int(round(x1 - pad_x)))
    y1 = max(0, int(round(y1 - pad_y)))
    x2 = min(w, int(round(x2 + pad_x)))
    y2 = min(h, int(round(y2 + pad_y)))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2].copy()
    return crop if crop.size else None


def apply_binary_mask_to_crop(crop: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None or crop is None or crop.size == 0:
        return crop
    try:
        import cv2

        mask_resized = cv2.resize(mask.astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
        out = crop.copy()
        out[mask_resized <= 0] = 0
        return out
    except Exception:
        return crop


@dataclass
class TrackletCandidate:
    track_id_a: int
    track_id_b: int
    similarity: float
    frame_gap: int | None
    distance_gap: float | None
    recommendation: str


class TorchreidExtractor:
    """Small optional wrapper around torchreid/OSNet.

    torchreid is intentionally imported lazily so the main backend and CLI can run
    without ReID dependencies installed.
    """

    def __init__(self, model_name: str = "osnet_x1_0", device: str = "auto") -> None:
        self.model_name = model_name
        self.device_name = self._normalize_device(device)
        self.torch = None
        self.model = None
        self._load_model()

    def _normalize_device(self, device: str) -> str:
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise ReIDUnavailableError(
                "ReID optional依存が未インストールです。torch / torchreid を別途インストールしてください。"
            ) from exc
        if device in {None, "", "auto"}:
            return "cuda" if torch.cuda.is_available() else "cpu"
        text = str(device).strip().lower()
        if text.isdigit():
            text = f"cuda:{text}"
        if text.startswith("cuda") and not torch.cuda.is_available():
            raise ReIDUnavailableError("CUDAが利用できないためReIDをcudaで実行できません。--device cpu を指定してください。")
        return text

    def _load_model(self) -> None:
        try:
            import torch
            import torchreid
        except ModuleNotFoundError as exc:
            name = getattr(exc, "name", "torchreid")
            raise ReIDUnavailableError(
                f"ReID optional依存が未インストールです: {name}\n"
                "例: python -m pip install torchreid torchvision"
            ) from exc
        self.torch = torch
        try:
            model = torchreid.models.build_model(name=self.model_name, num_classes=1000, pretrained=True)
            model.eval()
            model.to(self.device_name)
            self.model = model
        except Exception as exc:
            raise ReIDUnavailableError(f"ReIDモデルを読み込めませんでした: {exc}") from exc

    def preprocess(self, crop_bgr: np.ndarray):
        import cv2

        if crop_bgr is None or crop_bgr.size == 0:
            raise ValueError("empty crop")
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_AREA)
        arr = rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = self.torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device_name)
        return tensor

    def extract_embedding(self, crop_bgr: np.ndarray) -> np.ndarray:
        tensor = self.preprocess(crop_bgr)
        with self.torch.no_grad():
            features = self.model(tensor)
        embedding = features.detach().cpu().numpy().reshape(-1).astype(np.float32)
        return normalize_vector(embedding)


def build_merge_candidates(
    track_ids: list[int],
    embeddings: np.ndarray,
    metadata: dict[int, dict[str, Any]] | None = None,
    likely_threshold: float = 0.82,
    possible_threshold: float = 0.65,
) -> list[dict[str, Any]]:
    metadata = metadata or {}
    sims = cosine_similarity_matrix(embeddings)
    candidates: list[dict[str, Any]] = []
    for i, track_a in enumerate(track_ids):
        for j in range(i + 1, len(track_ids)):
            track_b = track_ids[j]
            sim = float(sims[i, j])
            meta_a = metadata.get(int(track_a), {})
            meta_b = metadata.get(int(track_b), {})
            frame_gap = None
            try:
                if meta_a.get("last_frame") is not None and meta_b.get("first_frame") is not None:
                    frame_gap = max(0, int(meta_b["first_frame"]) - int(meta_a["last_frame"]))
                    reverse_gap = max(0, int(meta_a["first_frame"]) - int(meta_b["last_frame"]))
                    frame_gap = min(frame_gap, reverse_gap) if reverse_gap else frame_gap
            except Exception:
                frame_gap = None
            distance_gap = None
            try:
                ax, ay = float(meta_a.get("last_x")), float(meta_a.get("last_y"))
                bx, by = float(meta_b.get("first_x")), float(meta_b.get("first_y"))
                if all(math.isfinite(v) for v in [ax, ay, bx, by]):
                    distance_gap = float(math.hypot(ax - bx, ay - by))
            except Exception:
                distance_gap = None
            if sim >= likely_threshold:
                recommendation = "likely_same"
            elif sim >= possible_threshold:
                recommendation = "possible"
            else:
                recommendation = "unlikely"
            if recommendation != "unlikely":
                candidates.append(
                    {
                        "track_id_a": int(track_a),
                        "track_id_b": int(track_b),
                        "similarity": sim,
                        "frame_gap": frame_gap,
                        "distance_gap": distance_gap,
                        "recommendation": recommendation,
                    }
                )
    candidates.sort(key=lambda item: float(item.get("similarity") or 0.0), reverse=True)
    return candidates
