from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


class ReIDUnavailableError(RuntimeError):
    """Raised when optional ReID dependencies are not installed."""


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        return arr.astype(np.float32)
    return (arr / norm).astype(np.float32)


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    normalized = np.vstack([normalize_vector(row) for row in np.asarray(embeddings, dtype=np.float32)])
    return np.clip(normalized @ normalized.T, -1.0, 1.0).astype(np.float32)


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


def _histogram_feature(crop_bgr: np.ndarray) -> np.ndarray:
    import cv2

    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("empty crop")
    crop = cv2.resize(crop_bgr, (96, 192), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    features: list[np.ndarray] = []
    hsv_hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]).reshape(-1)
    features.append(normalize_vector(hsv_hist))
    for channel in range(3):
        hist = cv2.calcHist([rgb], [channel], None, [24], [0, 256]).reshape(-1)
        features.append(normalize_vector(hist))

    height = hsv.shape[0]
    upper = hsv[: max(1, int(height * 0.52)), :, :]
    lower = hsv[int(height * 0.48) :, :, :]
    for part in (upper, lower):
        part_hist = cv2.calcHist([part], [0, 1], None, [24, 16], [0, 180, 0, 256]).reshape(-1)
        features.append(normalize_vector(part_hist))

    vector = np.concatenate(features).astype(np.float32)
    return normalize_vector(vector)


class FallbackAppearanceExtractor:
    """Dependency-light appearance embedding for candidate ranking.

    It is not a deep ReID model. It is intentionally conservative and is used as
    a preview/ranking signal for manual merge confirmation.
    """

    method_name = "fallback_color_histogram"

    def __init__(self, *_: Any, **__: Any) -> None:
        self.device_name = "cpu"
        self.model_name = self.method_name

    def extract_embedding(self, crop_bgr: np.ndarray) -> np.ndarray:
        return _histogram_feature(crop_bgr)


class TorchreidExtractor:
    """Small optional wrapper around torchreid/OSNet.

    torchreid is imported lazily so the backend and CLI can run without ReID
    dependencies installed.
    """

    method_name = "torchreid_osnet"

    def __init__(self, model_name: str = "osnet_x1_0", device: str = "auto") -> None:
        self.model_name = model_name
        self.device_name = self._normalize_device(device)
        self.torch = None
        self.model = None
        self._load_model()

    def _normalize_device(self, device: str | int | None) -> str:
        try:
            import torch
        except ModuleNotFoundError as exc:
            raise ReIDUnavailableError(
                "ReID optional dependencies are not installed. Install torch/torchreid or use --method fallback."
            ) from exc
        if device in {None, "", "auto"}:
            return "cuda" if torch.cuda.is_available() else "cpu"
        text = str(device).strip().lower()
        if text.isdigit():
            text = f"cuda:{text}"
        if text.startswith("cuda") and not torch.cuda.is_available():
            raise ReIDUnavailableError("CUDA is not available. Use --device cpu or --method fallback.")
        return text

    def _load_model(self) -> None:
        try:
            import torch
            import torchreid
        except ModuleNotFoundError as exc:
            name = getattr(exc, "name", "torchreid")
            raise ReIDUnavailableError(
                f"ReID optional dependency is not installed: {name}. Install requirements-reid.txt or use --method fallback."
            ) from exc
        self.torch = torch
        try:
            model = torchreid.models.build_model(name=self.model_name, num_classes=1000, pretrained=True)
            model.eval()
            model.to(self.device_name)
            self.model = model
        except Exception as exc:
            raise ReIDUnavailableError(f"Could not load ReID model {self.model_name}: {exc}") from exc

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


def create_reid_extractor(method: str = "auto", model_name: str = "osnet_x1_0", device: str = "auto"):
    normalized = (method or "auto").strip().lower()
    if normalized == "fallback":
        return FallbackAppearanceExtractor()
    if normalized in {"torchreid", "torchreid_osnet"}:
        return TorchreidExtractor(model_name=model_name, device=device)
    if normalized != "auto":
        raise ValueError("method must be auto, fallback, or torchreid")
    try:
        return TorchreidExtractor(model_name=model_name, device=device)
    except ReIDUnavailableError:
        return FallbackAppearanceExtractor()


@dataclass
class TrackletCandidate:
    track_id_a: int
    track_id_b: int
    similarity: float
    frame_gap: int | None
    distance_gap_px: float | None
    distance_gap_m: float | None
    team_label_match: bool | None
    temporal_overlap: bool
    recommendation: str
    reasons: list[str]


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except Exception:
        return None


def _interval(meta: dict[str, Any]) -> tuple[int | None, int | None]:
    start = meta.get("first_frame")
    end = meta.get("last_frame")
    try:
        start = int(start) if start is not None else None
        end = int(end) if end is not None else None
    except Exception:
        return None, None
    return start, end


def _temporal_overlap(meta_a: dict[str, Any], meta_b: dict[str, Any]) -> bool:
    a0, a1 = _interval(meta_a)
    b0, b1 = _interval(meta_b)
    if None in {a0, a1, b0, b1}:
        return False
    return max(int(a0), int(b0)) <= min(int(a1), int(b1))


def _frame_gap(meta_a: dict[str, Any], meta_b: dict[str, Any]) -> int | None:
    a0, a1 = _interval(meta_a)
    b0, b1 = _interval(meta_b)
    if None in {a0, a1, b0, b1}:
        return None
    if _temporal_overlap(meta_a, meta_b):
        return 0
    if int(a1) < int(b0):
        return int(b0) - int(a1)
    return int(a0) - int(b1)


def _endpoint_distance(meta_a: dict[str, Any], meta_b: dict[str, Any], suffix: str) -> float | None:
    a0, a1 = _interval(meta_a)
    b0, b1 = _interval(meta_b)
    if None in {a0, a1, b0, b1}:
        return None
    if int(a1) <= int(b0):
        ax = _safe_float(meta_a.get(f"last_x_{suffix}"))
        ay = _safe_float(meta_a.get(f"last_y_{suffix}"))
        bx = _safe_float(meta_b.get(f"first_x_{suffix}"))
        by = _safe_float(meta_b.get(f"first_y_{suffix}"))
    else:
        ax = _safe_float(meta_b.get(f"last_x_{suffix}"))
        ay = _safe_float(meta_b.get(f"last_y_{suffix}"))
        bx = _safe_float(meta_a.get(f"first_x_{suffix}"))
        by = _safe_float(meta_a.get(f"first_y_{suffix}"))
    if None in {ax, ay, bx, by}:
        return None
    return float(math.hypot(float(ax) - float(bx), float(ay) - float(by)))


def _downgrade(recommendation: str) -> str:
    if recommendation == "likely_same":
        return "possible"
    if recommendation == "possible":
        return "unlikely"
    return recommendation


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _tracklet_summary(track_id: int, meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "track_id": int(track_id),
        "frame_start": meta.get("first_frame"),
        "frame_end": meta.get("last_frame"),
        "frame_count": meta.get("frame_count"),
        "team_label": meta.get("team_label") or "unknown",
        "player_name": meta.get("player_name"),
        "jersey_number": meta.get("jersey_number"),
        "assigned_identity_id": meta.get("assigned_identity_id"),
        "average_confidence": meta.get("average_confidence"),
        "warnings": meta.get("warnings") or [],
    }


def _timeline_relation(frame_gap: int | None, temporal_overlap: bool) -> str:
    if temporal_overlap:
        return "overlap"
    if frame_gap is None:
        return "unknown"
    if frame_gap <= 30:
        return "adjacent"
    if frame_gap <= 900:
        return "no_overlap"
    return "far"


def _spatial_relation(distance_gap_m: float | None, distance_gap_px: float | None) -> str:
    if distance_gap_m is not None:
        if distance_gap_m <= 12.0:
            return "near"
        if distance_gap_m <= 20.0:
            return "medium"
        return "far"
    if distance_gap_px is not None:
        if distance_gap_px <= 600.0:
            return "near"
        if distance_gap_px <= 1200.0:
            return "medium"
        return "far"
    return "unknown"


def _avg_confidence(meta_a: dict[str, Any], meta_b: dict[str, Any]) -> float | None:
    values = [_safe_float(meta_a.get("average_confidence")), _safe_float(meta_b.get("average_confidence"))]
    values = [value for value in values if value is not None]
    if not values:
        return None
    return float(sum(values) / len(values))


def _length_score(meta_a: dict[str, Any], meta_b: dict[str, Any]) -> float:
    counts = []
    for meta in (meta_a, meta_b):
        value = meta.get("frame_count")
        try:
            counts.append(float(value))
        except Exception:
            pass
    if not counts:
        return 0.4
    return _clip01(min(counts) / 90.0)


def _score_candidate(
    similarity: float,
    team_label_match: bool | None,
    distance_gap_m: float | None,
    distance_gap_px: float | None,
    frame_gap: int | None,
    temporal_overlap: bool,
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
    likely_threshold: float,
    possible_threshold: float,
) -> tuple[float, list[str], list[str]]:
    score_reasons: list[str] = []
    filter_flags: list[str] = []
    similarity_score = _clip01((float(similarity) - 0.70) / 0.30)
    score = 0.44 * similarity_score
    score_reasons.append(f"similarity_score={similarity_score:.2f}")

    if team_label_match is True:
        score += 0.18
        score_reasons.append("team_label_match")
    elif team_label_match is False:
        score -= 0.28
        filter_flags.append("team_label_mismatch")
    else:
        score += 0.05
        filter_flags.append("team_label_unknown")

    spatial = _spatial_relation(distance_gap_m, distance_gap_px)
    if spatial == "near":
        score += 0.16
        score_reasons.append("spatial_near")
    elif spatial == "medium":
        score += 0.06
        filter_flags.append("distance_medium")
    elif spatial == "far":
        score -= 0.22
        filter_flags.append("distance_far")
    else:
        score -= 0.04
        filter_flags.append("distance_unknown")
    if distance_gap_m is not None and distance_gap_m > 20.0:
        score -= 0.18
        filter_flags.append("distance_gap_m_gt_20")
    if distance_gap_px is not None and distance_gap_px > 1600.0:
        score -= 0.12
        filter_flags.append("distance_gap_px_large")

    timeline = _timeline_relation(frame_gap, temporal_overlap)
    if timeline == "overlap":
        score -= 0.55
        filter_flags.append("temporal_overlap")
    elif timeline == "adjacent":
        score += 0.08
        score_reasons.append("timeline_adjacent")
    elif timeline == "no_overlap":
        score += 0.04
        score_reasons.append("timeline_no_overlap")
    elif timeline == "far":
        score -= 0.08
        filter_flags.append("frame_gap_far")

    warnings_a = set(meta_a.get("warnings") or [])
    warnings_b = set(meta_b.get("warnings") or [])
    if "short_track" in warnings_a or "short_track" in warnings_b:
        score -= 0.16
        filter_flags.append("short_track_reference")
    if "low_confidence" in warnings_a or "low_confidence" in warnings_b:
        score -= 0.12
        filter_flags.append("low_confidence_warning")

    confidence = _avg_confidence(meta_a, meta_b)
    if confidence is None:
        score += 0.03
        filter_flags.append("confidence_unknown")
    elif confidence >= 0.65:
        score += 0.08
        score_reasons.append("confidence_high")
    elif confidence >= 0.35:
        score += 0.04
        score_reasons.append("confidence_ok")
    else:
        score -= 0.14
        filter_flags.append("confidence_low")

    length_score = _length_score(meta_a, meta_b)
    score += 0.06 * length_score
    score_reasons.append(f"length_score={length_score:.2f}")

    ida = meta_a.get("assigned_identity_id")
    idb = meta_b.get("assigned_identity_id")
    if ida and idb and str(ida) != str(idb):
        score -= 0.22
        filter_flags.append("assigned_identity_conflict")
    elif ida and idb and str(ida) == str(idb):
        score += 0.05
        score_reasons.append("already_same_identity")

    return _clip01(score), score_reasons, filter_flags


def build_merge_candidates(
    track_ids: list[int],
    embeddings: np.ndarray,
    metadata: dict[int, dict[str, Any]] | None = None,
    likely_threshold: float = 0.94,
    possible_threshold: float = 0.75,
    max_candidates: int = 200,
) -> list[dict[str, Any]]:
    metadata = metadata or {}
    sims = cosine_similarity_matrix(embeddings)
    candidates: list[dict[str, Any]] = []
    min_output_similarity = max(0.0, min(float(possible_threshold), 0.72) - 0.08)
    for i, track_a in enumerate(track_ids):
        for j in range(i + 1, len(track_ids)):
            track_b = track_ids[j]
            sim = float(sims[i, j])
            if sim < min_output_similarity:
                continue
            meta_a = metadata.get(int(track_a), {})
            meta_b = metadata.get(int(track_b), {})
            frame_gap = _frame_gap(meta_a, meta_b)
            temporal_overlap = _temporal_overlap(meta_a, meta_b)
            distance_gap_px = _endpoint_distance(meta_a, meta_b, "px")
            distance_gap_m = _endpoint_distance(meta_a, meta_b, "m")
            team_a = str(meta_a.get("team_label") or "unknown")
            team_b = str(meta_b.get("team_label") or "unknown")
            team_label_match = None if "unknown" in {team_a, team_b} else team_a == team_b
            candidate_score, score_reasons, filter_flags = _score_candidate(
                sim,
                team_label_match,
                distance_gap_m,
                distance_gap_px,
                frame_gap,
                temporal_overlap,
                meta_a,
                meta_b,
                likely_threshold=float(likely_threshold),
                possible_threshold=float(possible_threshold),
            )
            short_track = "short_track_reference" in filter_flags
            low_conf = "confidence_low" in filter_flags or "low_confidence_warning" in filter_flags
            assigned_conflict = "assigned_identity_conflict" in filter_flags
            spatial = _spatial_relation(distance_gap_m, distance_gap_px)
            timeline = _timeline_relation(frame_gap, temporal_overlap)
            distance_ok_for_likely = (distance_gap_m is not None and distance_gap_m <= 12.0) or (
                distance_gap_m is None and distance_gap_px is not None and distance_gap_px <= 600.0
            )

            if (
                sim >= float(likely_threshold)
                and candidate_score >= 0.70
                and team_label_match is True
                and not temporal_overlap
                and distance_ok_for_likely
                and not short_track
                and not low_conf
                and not assigned_conflict
            ):
                recommendation = "likely_same"
            elif candidate_score >= 0.58 and sim >= float(possible_threshold) and not temporal_overlap and team_label_match is not False:
                recommendation = "possible"
            elif candidate_score >= 0.38 or sim >= float(possible_threshold):
                recommendation = "review"
            else:
                recommendation = "unlikely"

            is_recommended = recommendation in {"likely_same", "possible"} and candidate_score >= 0.58
            reasons = [f"similarity={sim:.3f}", f"candidate_score={candidate_score:.3f}"] + score_reasons + filter_flags
            candidate = {
                "track_id_a": int(track_a),
                "track_id_b": int(track_b),
                "similarity": sim,
                "candidate_score": candidate_score,
                "rank": None,
                "frame_gap": frame_gap,
                "distance_gap_px": distance_gap_px,
                "distance_gap_m": distance_gap_m,
                "team_label_match": team_label_match,
                "temporal_overlap": bool(temporal_overlap),
                "recommendation": recommendation,
                "is_recommended": bool(is_recommended),
                "reasons": reasons,
                "score_reasons": score_reasons,
                "filter_flags": sorted(set(filter_flags)),
                "crop_preview_a": meta_a.get("crop_preview"),
                "crop_preview_b": meta_b.get("crop_preview"),
                "crop_previews_a": list(meta_a.get("crop_previews") or [])[:3],
                "crop_previews_b": list(meta_b.get("crop_previews") or [])[:3],
                "tracklet_a": _tracklet_summary(int(track_a), meta_a),
                "tracklet_b": _tracklet_summary(int(track_b), meta_b),
                "timeline_relation": timeline,
                "spatial_relation": {
                    "relation": spatial,
                    "distance_gap_m": distance_gap_m,
                    "distance_gap_px": distance_gap_px,
                },
                "already_assigned_identity_id_a": meta_a.get("assigned_identity_id"),
                "already_assigned_identity_id_b": meta_b.get("assigned_identity_id"),
            }
            candidates.append(candidate)
    rec_rank = {"likely_same": 3, "possible": 2, "review": 1, "unlikely": 0}
    candidates.sort(
        key=lambda item: (
            float(item.get("candidate_score") or 0.0),
            rec_rank.get(str(item.get("recommendation")), 0),
            float(item.get("similarity") or 0.0),
        ),
        reverse=True,
    )
    for rank, item in enumerate(candidates, start=1):
        item["rank"] = rank
    return candidates[: max(1, int(max_candidates))]
