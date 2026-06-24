from __future__ import annotations

from dataclasses import dataclass

from .player_identity import (
    color_similarity_from_features,
    dominant_hsv_from_features,
    dominant_hsv_from_profile,
    hue_distance,
)


@dataclass(frozen=True)
class TeamClassification:
    label: str
    score: float
    reason: str = ""


def classify_team_from_features(
    color_features: dict,
    target_profile: dict | None,
    target_team: str = "team_a",
    role_label: str = "",
    prefer_mask: bool = False,
) -> TeamClassification:
    """HSV特徴だけでチームを粗く分類する。

    初期MVPでは対象選手の色をtarget_teamとし、似ている候補を同チーム扱いにする。
    """
    target_team = normalize_team_label(target_team)
    if role_label == "referee":
        return TeamClassification("referee", 1.0, "role_referee")
    if not target_profile:
        return TeamClassification("unknown", 0.0, "no_target_profile")

    use_mask = bool(prefer_mask and color_features.get("mask_available") and target_profile.get("mask_available"))
    color_score = color_similarity_from_features(color_features, target_profile, prefer_mask=use_mask)
    candidate_hsv = dominant_hsv_from_features(color_features, prefer_mask=use_mask)
    target_hsv = dominant_hsv_from_profile(target_profile, prefer_mask=use_mask)
    if candidate_hsv is None or target_hsv is None:
        if color_score >= 0.45:
            return TeamClassification(target_team, float(color_score), "histogram_match_masked" if use_mask else "histogram_match")
        return TeamClassification("unknown", float(color_score), "missing_dominant_color_masked" if use_mask else "missing_dominant_color")

    hue_diff = hue_distance(candidate_hsv[0], target_hsv[0])
    saturation = candidate_hsv[1]
    value = candidate_hsv[2]

    if color_score >= 0.45 or (hue_diff <= 16 and saturation >= 35 and value >= 45):
        return TeamClassification(
            target_team,
            float(max(color_score, 1.0 - hue_diff / 45.0)),
            "target_color_match_masked" if use_mask else "target_color_match",
        )

    if hue_diff >= 28 and saturation >= 45 and value >= 55:
        return TeamClassification(
            opponent_team_label(target_team),
            float(min(1.0, hue_diff / 90.0)),
            "different_hue_masked" if use_mask else "different_hue",
        )

    return TeamClassification("unknown", float(color_score), "ambiguous_color_masked" if use_mask else "ambiguous_color")


def normalize_team_label(label: str | None) -> str:
    if label in {"team_a", "team_b"}:
        return str(label)
    return "team_a"


def opponent_team_label(target_team: str) -> str:
    return "team_b" if normalize_team_label(target_team) == "team_a" else "team_a"
