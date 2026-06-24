from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .player_identity import crop_bbox, crop_mask_for_bbox, dominant_colors_hsv, split_body_regions


@dataclass(frozen=True)
class RoleClassification:
    label: str
    score: float
    reason: str = ""


def classify_role(frame, bbox: tuple[float, float, float, float], mask=None) -> RoleClassification:
    """上半身色だけを見る簡易ルールベース分類。"""
    crop = crop_bbox(frame, bbox)
    if crop.size == 0:
        return RoleClassification("unknown", 0.0, "empty_bbox")

    upper, _lower = split_body_regions(crop)
    crop_mask = crop_mask_for_bbox(mask, bbox, frame.shape) if mask is not None else None
    upper_mask = None
    if crop_mask is not None and crop_mask.any():
        upper_mask, _lower_mask = split_body_regions(crop_mask)
    colors = dominant_colors_hsv(upper, upper_mask, k=2)
    if not colors:
        return RoleClassification("unknown", 0.0, "no_color")

    hsv = colors[0]["hsv"]
    hue, saturation, value = [float(v) for v in hsv]
    ratio = float(colors[0].get("ratio", 1.0))

    referee_score, reason = referee_color_score(hue, saturation, value)
    referee_score *= min(1.0, max(0.35, ratio + 0.25))
    if referee_score >= 0.58:
        suffix = "_masked" if upper_mask is not None else ""
        return RoleClassification("referee", float(np.clip(referee_score, 0.0, 1.0)), reason + suffix)

    # かなり曖昧な色はunknownにして、候補から強くは落とさない。
    if saturation < 20 and value < 100:
        return RoleClassification("unknown", 0.35, "dark_low_saturation")
    return RoleClassification("player", 0.5, "default_player_masked" if upper_mask is not None else "default_player")


def referee_color_score(hue: float, saturation: float, value: float) -> tuple[float, str]:
    # OpenCV HSV: H=0..179, S/V=0..255
    if value < 65:
        return 0.82, "black"
    if value < 90 and saturation < 90:
        return 0.70, "dark_black"
    if 18 <= hue <= 42 and saturation >= 80 and value >= 135:
        return 0.90, "fluorescent_yellow"
    if 138 <= hue <= 176 and saturation >= 55 and value >= 120:
        return 0.86, "pink_magenta"
    if 82 <= hue <= 108 and saturation >= 45 and value >= 125:
        return 0.80, "cyan_light_blue"
    return 0.0, "not_referee_color"


def draw_role_debug_patch(frame, bbox: tuple[float, float, float, float]) -> RoleClassification:
    """将来の可視確認用に、分類だけを安全に呼べる薄い入口。"""
    try:
        return classify_role(frame, bbox)
    except cv2.error:
        return RoleClassification("unknown", 0.0, "cv2_error")
