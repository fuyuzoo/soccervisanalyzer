from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


POSITIONS = ["GK", "CB", "LB", "RB", "DMF", "CMF", "AMF", "LW", "RW", "ST"]


def _bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    series = df[column]
    if series.dtype == bool:
        return series.fillna(False)
    return series.fillna(False).astype(str).str.lower().isin({"true", "1", "yes", "y"})


def estimate_position(
    df: pd.DataFrame,
    pitch_width_m: float,
    pitch_height_m: float,
    attack_direction: str = "left_to_right",
) -> dict[str, Any]:
    valid = (
        df.get("pitch_x_m", pd.Series(index=df.index, dtype="float64")).notna()
        & df.get("pitch_y_m", pd.Series(index=df.index, dtype="float64")).notna()
        & (~_bool_series(df, "lost_flag"))
    )
    if not valid.any():
        return {
            "estimated_position": "unknown",
            "confidence": 0.0,
            "candidates": [],
            "reason": "有効なピッチ座標がありません。",
        }

    x = pd.to_numeric(df.loc[valid, "pitch_x_m"], errors="coerce")
    y = pd.to_numeric(df.loc[valid, "pitch_y_m"], errors="coerce")
    x_attack = (pitch_width_m - x) if attack_direction == "right_to_left" else x
    x_norm = (x_attack / max(float(pitch_width_m), 1e-6)).clip(0.0, 1.0)
    y_norm = (y / max(float(pitch_height_m), 1e-6)).clip(0.0, 1.0)

    avg_x = float(x_norm.mean())
    avg_y = float(y_norm.mean())
    range_x = float(x_norm.quantile(0.9) - x_norm.quantile(0.1))
    range_y = float(y_norm.quantile(0.9) - y_norm.quantile(0.1))

    if avg_x < 0.12 and range_x < 0.20:
        position = "GK"
    elif avg_x < 0.34:
        if avg_y < 0.33:
            position = "LB"
        elif avg_y > 0.67:
            position = "RB"
        else:
            position = "CB"
    elif avg_x < 0.56:
        if range_x < 0.22 and avg_x < 0.46:
            position = "DMF"
        else:
            position = "CMF"
    elif avg_x < 0.75:
        if avg_y < 0.28:
            position = "LW"
        elif avg_y > 0.72:
            position = "RW"
        else:
            position = "AMF"
    else:
        if avg_y < 0.25:
            position = "LW"
        elif avg_y > 0.75:
            position = "RW"
        else:
            position = "ST"

    centrality = 1.0 - min(1.0, abs(avg_y - 0.5) * 2.0)
    spread_penalty = min(0.35, (range_x + range_y) * 0.25)
    confidence = float(max(0.35, min(0.95, 0.78 - spread_penalty + (0.08 if centrality > 0.45 else 0.0))))

    candidates = []
    for candidate in POSITIONS:
        score = 0.25
        if candidate == position:
            score = confidence
        elif candidate in {"CMF", "DMF", "AMF"} and position in {"CMF", "DMF", "AMF"}:
            score = max(0.35, confidence - 0.18)
        elif candidate in {"LW", "RW"} and position in {"LW", "RW"}:
            score = max(0.30, confidence - 0.22)
        candidates.append({"position": candidate, "score": float(score)})
    candidates = sorted(candidates, key=lambda item: item["score"], reverse=True)

    return {
        "estimated_position": position,
        "confidence": confidence,
        "attack_direction": attack_direction,
        "average_pitch_x_m": float(x.mean()),
        "average_pitch_y_m": float(y.mean()),
        "average_attack_x_ratio": avg_x,
        "average_y_ratio": avg_y,
        "range_x_ratio_p10_p90": range_x,
        "range_y_ratio_p10_p90": range_y,
        "candidates": candidates[:5],
        "reason": "平均位置、攻撃方向基準の前後位置、左右レーン、行動範囲からルールベースで推定しています。",
    }
