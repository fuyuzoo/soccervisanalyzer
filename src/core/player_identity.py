from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np


def create_target_profile(
    frame,
    bbox: tuple[float, float, float, float],
    initial_frame: int,
    sam_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """初期bboxから対象選手の簡易プロファイルを作る。"""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    features = extract_bbox_color_features(frame, bbox)
    profile = {
        "initial_frame": int(initial_frame),
        "initial_bbox": [x1, y1, x2, y2],
        "dominant_colors_hsv": features["dominant_colors_hsv"],
        "upper_body_color_hist": features["upper_body_color_hist"],
        "lower_body_color_hist": features["lower_body_color_hist"],
        "bbox_width": width,
        "bbox_height": height,
        "aspect_ratio": width / height,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if sam_features and sam_features.get("mask_available"):
        profile.update(
            {
                "mask_available": True,
                "mask_person_ratio": float(sam_features.get("mask_person_ratio") or 0.0),
                "mask_quality_score": float(sam_features.get("mask_quality_score") or 0.0),
                "masked_upper_body_color_hist": sam_features.get("masked_upper_body_color_hist", empty_color_hist()),
                "masked_lower_body_color_hist": sam_features.get("masked_lower_body_color_hist", empty_color_hist()),
                "masked_dominant_colors_hsv": sam_features.get("masked_dominant_colors_hsv", []),
            }
        )
    return profile


def extract_bbox_color_features(
    frame,
    bbox: tuple[float, float, float, float],
    mask: np.ndarray | None = None,
    mask_quality_score: float | None = None,
) -> dict[str, Any]:
    crop = crop_bbox(frame, bbox)
    if crop.size == 0:
        empty_hist = empty_color_hist()
        return {
            "dominant_colors_hsv": [],
            "upper_body_color_hist": empty_hist,
            "lower_body_color_hist": empty_hist,
            "mask_available": False,
            "mask_person_ratio": 0.0,
            "mask_quality_score": None,
            "masked_dominant_colors_hsv": [],
            "masked_upper_body_color_hist": empty_hist,
            "masked_lower_body_color_hist": empty_hist,
        }

    upper, lower = split_body_regions(crop)
    features = {
        "dominant_colors_hsv": dominant_colors_hsv(crop),
        "upper_body_color_hist": hsv_histogram(upper),
        "lower_body_color_hist": hsv_histogram(lower),
        "mask_available": False,
        "mask_person_ratio": 0.0,
        "mask_quality_score": mask_quality_score,
        "masked_dominant_colors_hsv": [],
        "masked_upper_body_color_hist": empty_color_hist(),
        "masked_lower_body_color_hist": empty_color_hist(),
    }
    crop_mask = crop_mask_for_bbox(mask, bbox, frame.shape) if mask is not None else None
    if crop_mask is not None and crop_mask.any():
        upper_mask, lower_mask = split_body_regions(crop_mask)
        x1, y1, x2, y2 = clip_bbox(bbox, frame.shape[1], frame.shape[0])
        bbox_area = max(1.0, float((x2 - x1) * (y2 - y1)))
        mask_area = float(crop_mask.astype(bool).sum())
        features.update(
            {
                "mask_available": True,
                "mask_person_ratio": float(mask_area / bbox_area),
                "masked_dominant_colors_hsv": dominant_colors_hsv(crop, crop_mask),
                "masked_upper_body_color_hist": hsv_histogram(upper, upper_mask),
                "masked_lower_body_color_hist": hsv_histogram(lower, lower_mask),
            }
        )
    return features


def color_similarity(frame, bbox: tuple[float, float, float, float], target_profile: dict[str, Any] | None) -> float:
    if not target_profile:
        return 0.0
    features = extract_bbox_color_features(frame, bbox)
    return color_similarity_from_features(features, target_profile)


def color_similarity_from_features(
    features: dict[str, Any],
    target_profile: dict[str, Any] | None,
    prefer_mask: bool = False,
) -> float:
    if not target_profile:
        return 0.0
    if prefer_mask and features.get("mask_available") and target_profile.get("mask_available"):
        upper = histogram_similarity(
            features.get("masked_upper_body_color_hist"),
            target_profile.get("masked_upper_body_color_hist"),
        )
        lower = histogram_similarity(
            features.get("masked_lower_body_color_hist"),
            target_profile.get("masked_lower_body_color_hist"),
        )
        return float(np.clip((upper * 0.65) + (lower * 0.35), 0.0, 1.0))
    upper = histogram_similarity(features["upper_body_color_hist"], target_profile.get("upper_body_color_hist"))
    lower = histogram_similarity(features["lower_body_color_hist"], target_profile.get("lower_body_color_hist"))
    return float(np.clip((upper * 0.65) + (lower * 0.35), 0.0, 1.0))


def masked_color_similarity_from_features(features: dict[str, Any], target_profile: dict[str, Any] | None) -> float | None:
    if not features.get("mask_available") or not (target_profile or {}).get("mask_available"):
        return None
    return color_similarity_from_features(features, target_profile, prefer_mask=True)


def dominant_hsv_from_features(features: dict[str, Any], prefer_mask: bool = False) -> list[float] | None:
    colors = (features.get("masked_dominant_colors_hsv") if prefer_mask else None) or features.get("dominant_colors_hsv") or []
    if not colors:
        return None
    hsv = colors[0].get("hsv")
    if not hsv or len(hsv) < 3:
        return None
    return [float(hsv[0]), float(hsv[1]), float(hsv[2])]


def dominant_hsv_from_profile(target_profile: dict[str, Any] | None, prefer_mask: bool = False) -> list[float] | None:
    if not target_profile:
        return None
    colors = (target_profile.get("masked_dominant_colors_hsv") if prefer_mask else None) or target_profile.get("dominant_colors_hsv") or []
    if not colors:
        return None
    hsv = colors[0].get("hsv")
    if not hsv or len(hsv) < 3:
        return None
    return [float(hsv[0]), float(hsv[1]), float(hsv[2])]


def hue_distance(hue_a: float, hue_b: float) -> float:
    diff = abs(float(hue_a) - float(hue_b))
    return float(min(diff, 180.0 - diff))


def bbox_size_similarity(bbox: tuple[float, float, float, float], target_profile: dict[str, Any] | None) -> float:
    if not target_profile:
        return 0.5
    x1, y1, x2, y2 = [float(v) for v in bbox]
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    ref_width = max(1.0, float(target_profile.get("bbox_width") or width))
    ref_height = max(1.0, float(target_profile.get("bbox_height") or height))
    width_score = 1.0 - min(abs(width - ref_width) / max(width, ref_width), 1.0)
    height_score = 1.0 - min(abs(height - ref_height) / max(height, ref_height), 1.0)
    aspect = width / height
    ref_aspect = float(target_profile.get("aspect_ratio") or aspect)
    aspect_score = 1.0 - min(abs(aspect - ref_aspect) / max(aspect, ref_aspect, 0.01), 1.0)
    return float(np.clip((width_score * 0.35) + (height_score * 0.35) + (aspect_score * 0.30), 0.0, 1.0))


def position_similarity(
    previous_foot: tuple[float, float] | None,
    current_foot: tuple[float, float],
    max_distance_px: float,
) -> float:
    if previous_foot is None:
        return 0.5
    distance = float(np.hypot(previous_foot[0] - current_foot[0], previous_foot[1] - current_foot[1]))
    if max_distance_px <= 0:
        return 0.0
    return float(np.clip(1.0 - (distance / max_distance_px), 0.0, 1.0))


def crop_bbox(frame, bbox: tuple[float, float, float, float]):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = clip_bbox(bbox, width, height)
    if x2 <= x1 or y2 <= y1:
        return frame[0:0, 0:0]
    return frame[y1:y2, x1:x2]


def clip_bbox(bbox: tuple[float, float, float, float], frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    x1 = max(0, min(frame_width - 1, x1))
    x2 = max(0, min(frame_width, x2))
    y1 = max(0, min(frame_height - 1, y1))
    y2 = max(0, min(frame_height, y2))
    return x1, y1, x2, y2


def split_body_regions(crop):
    height = crop.shape[0]
    if height < 4:
        return crop, crop
    # 頭部や足元の芝混入を少し避け、胴体に寄せて上下を分ける。
    upper_start = int(height * 0.12)
    upper_end = max(upper_start + 1, int(height * 0.52))
    lower_start = int(height * 0.48)
    lower_end = max(lower_start + 1, int(height * 0.95))
    return crop[upper_start:upper_end, :], crop[lower_start:lower_end, :]


def hsv_histogram(image, mask: np.ndarray | None = None) -> list[float]:
    if image.size == 0:
        return empty_color_hist()
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    valid_mask = cv2.inRange(hsv, (0, 20, 25), (179, 255, 255))
    if mask is not None:
        mask_uint8 = mask.astype(np.uint8)
        if mask_uint8.size and mask_uint8.max() <= 1:
            mask_uint8 *= 255
        if mask_uint8.shape[:2] != valid_mask.shape[:2]:
            mask_uint8 = cv2.resize(mask_uint8, (valid_mask.shape[1], valid_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        valid_mask = cv2.bitwise_and(valid_mask, mask_uint8)
    hist = cv2.calcHist([hsv], [0, 1], valid_mask, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
    return [float(v) for v in hist.flatten()]


def empty_color_hist() -> list[float]:
    return [0.0] * (18 * 16)


def histogram_similarity(hist_a: list[float] | None, hist_b: list[float] | None) -> float:
    if not hist_a or not hist_b or len(hist_a) != len(hist_b):
        return 0.0
    a = np.asarray(hist_a, dtype=np.float32)
    b = np.asarray(hist_b, dtype=np.float32)
    if float(a.sum()) <= 0.0 or float(b.sum()) <= 0.0:
        return 0.0
    distance = cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)
    return float(np.clip(1.0 - distance, 0.0, 1.0))


def dominant_colors_hsv(image, mask: np.ndarray | None = None, k: int = 3) -> list[dict[str, Any]]:
    if image.size == 0:
        return []
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    valid_mask = cv2.inRange(hsv, (0, 25, 30), (179, 255, 255))
    if mask is not None:
        mask_uint8 = mask.astype(np.uint8)
        if mask_uint8.size and mask_uint8.max() <= 1:
            mask_uint8 *= 255
        if mask_uint8.shape[:2] != valid_mask.shape[:2]:
            mask_uint8 = cv2.resize(mask_uint8, (valid_mask.shape[1], valid_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        valid_mask = cv2.bitwise_and(valid_mask, mask_uint8)
    pixels = hsv[valid_mask > 0].reshape(-1, 3)
    if pixels.size == 0:
        pixels = hsv.reshape(-1, 3)
    if len(pixels) == 0:
        return []
    if len(pixels) > 5000:
        step = max(1, len(pixels) // 5000)
        pixels = pixels[::step]
    pixels32 = np.float32(pixels)
    clusters = min(k, len(pixels32))
    if clusters <= 1:
        center = pixels32.mean(axis=0)
        return [{"hsv": [float(v) for v in center], "ratio": 1.0}]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _compactness, labels, centers = cv2.kmeans(
        pixels32,
        clusters,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    counts = np.bincount(labels.flatten(), minlength=clusters)
    total = float(counts.sum()) or 1.0
    order = np.argsort(counts)[::-1]
    return [
        {"hsv": [float(v) for v in centers[index]], "ratio": float(counts[index] / total)}
        for index in order
    ]


def crop_mask_for_bbox(mask: np.ndarray | None, bbox: tuple[float, float, float, float], frame_shape) -> np.ndarray | None:
    if mask is None:
        return None
    if mask.ndim > 2:
        mask = mask[:, :, 0]
    frame_height, frame_width = frame_shape[:2]
    if mask.shape[:2] != (frame_height, frame_width):
        mask = cv2.resize(mask.astype(np.uint8), (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)
    x1, y1, x2, y2 = clip_bbox(bbox, frame_width, frame_height)
    if x2 <= x1 or y2 <= y1:
        return None
    return mask[y1:y2, x1:x2].astype(bool)
