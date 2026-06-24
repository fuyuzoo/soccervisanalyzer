from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _numeric(df: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def _text(df: pd.DataFrame, column: str, default: str = "") -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype="object")
    return df[column].fillna(default).astype(str)


def _bool(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index, dtype="bool")
    values = df[column]
    if values.dtype == bool:
        return values.fillna(False)
    return values.fillna(False).astype(str).str.lower().isin({"1", "true", "yes", "y"})


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def _mean(series: pd.Series) -> float | None:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return None
    return float(valid.mean())


def _count_by_label(series: pd.Series, labels: list[str]) -> dict[str, int]:
    normalized = series.fillna("unknown").astype(str).str.lower().replace({"": "unknown", "nan": "unknown"})
    return {label: int((normalized == label).sum()) for label in labels}


def add_mask_analytics_columns(df: pd.DataFrame) -> pd.DataFrame:
    """SAM由来の品質列を補う。追跡判断には使わず、分析CSV用にだけ整形する。"""
    out = df.copy()
    if out.empty:
        for column in (
            "bbox_area",
            "mask_area",
            "mask_person_ratio",
            "mask_bbox_iou",
            "mask_quality_score",
            "mask_compactness",
            "mask_fragment_count",
            "team_confidence",
            "masked_team_confidence",
        ):
            if column not in out.columns:
                out[column] = []
        return out

    bbox_area = _numeric(out, "bbox_area")
    if bbox_area.isna().all() and {"bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}.issubset(out.columns):
        width = (_numeric(out, "bbox_x2") - _numeric(out, "bbox_x1")).clip(lower=0)
        height = (_numeric(out, "bbox_y2") - _numeric(out, "bbox_y1")).clip(lower=0)
        bbox_area = width * height
    out["bbox_area"] = bbox_area

    mask_area = _numeric(out, "mask_area")
    ratio = _numeric(out, "mask_person_ratio")
    if mask_area.isna().all() and ratio.notna().any():
        mask_area = ratio * bbox_area
    elif ratio.isna().all() and mask_area.notna().any():
        ratio = (mask_area / bbox_area.replace(0, np.nan)).clip(lower=0.0, upper=1.0)
    out["mask_area"] = mask_area
    out["mask_person_ratio"] = ratio

    if "mask_bbox_iou" not in out.columns:
        # bbox内マスクだけをCSVに持つ場合、maskはbbox内にある前提で面積比を近似IoUとして記録する。
        out["mask_bbox_iou"] = (mask_area / bbox_area.replace(0, np.nan)).clip(lower=0.0, upper=1.0)
    else:
        out["mask_bbox_iou"] = _numeric(out, "mask_bbox_iou")

    if "mask_quality_score" not in out.columns:
        out["mask_quality_score"] = np.nan
    else:
        out["mask_quality_score"] = _numeric(out, "mask_quality_score")

    if "mask_compactness" not in out.columns:
        out["mask_compactness"] = np.nan
    else:
        out["mask_compactness"] = _numeric(out, "mask_compactness")

    if "mask_fragment_count" not in out.columns:
        out["mask_fragment_count"] = np.nan
    else:
        out["mask_fragment_count"] = _numeric(out, "mask_fragment_count")

    if "team_confidence" not in out.columns:
        out["team_confidence"] = _numeric(out, "team_score")
    else:
        out["team_confidence"] = _numeric(out, "team_confidence")

    if "masked_team_confidence" not in out.columns:
        masked_label = _text(out, "masked_team_label")
        masked_similarity = _numeric(out, "masked_color_similarity")
        out["masked_team_confidence"] = masked_similarity.where(masked_label.str.len() > 0)
    else:
        out["masked_team_confidence"] = _numeric(out, "masked_team_confidence")

    return out


def summarize_mask_quality(df: pd.DataFrame) -> dict[str, Any]:
    enriched = add_mask_analytics_columns(df)
    total = int(len(enriched))
    mask_available = _bool(enriched, "mask_available")
    sam_used = _bool(enriched, "sam_used")
    return {
        "total_rows": total,
        "mask_available_count": int(mask_available.sum()),
        "sam_used_count": int(sam_used.sum()),
        "sam_usage_rate": float(sam_used.sum() / total) if total else 0.0,
        "mask_available_rate": float(mask_available.sum() / total) if total else 0.0,
        "average_mask_quality_score": _mean(enriched["mask_quality_score"]),
        "average_mask_person_ratio": _mean(enriched["mask_person_ratio"]),
        "average_mask_bbox_iou": _mean(enriched["mask_bbox_iou"]),
        "average_mask_area": _mean(enriched["mask_area"]),
        "average_mask_compactness": _mean(enriched["mask_compactness"]),
        "average_mask_fragment_count": _mean(enriched["mask_fragment_count"]),
        "note": "mask_compactness と mask_fragment_count はマスク形状を保存していない既存CSVでは空になります。",
    }


def summarize_team_classification(df: pd.DataFrame) -> dict[str, Any]:
    enriched = add_mask_analytics_columns(df)
    labels = ["team_a", "team_b", "unknown"]
    counts = _count_by_label(_text(enriched, "team_label", "unknown"), labels)
    masked_counts = _count_by_label(_text(enriched, "masked_team_label", "unknown"), labels)
    total = int(len(enriched))
    unknown_count = counts.get("unknown", 0)
    return {
        "total_rows": total,
        "team_a_count": counts.get("team_a", 0),
        "team_b_count": counts.get("team_b", 0),
        "unknown_count": unknown_count,
        "counts": counts,
        "masked_counts": masked_counts,
        "average_confidence": _mean(enriched["team_confidence"]),
        "average_masked_confidence": _mean(enriched["masked_team_confidence"]),
        "unknown_rate": float(unknown_count / total) if total else 0.0,
    }


def summarize_role_classification(df: pd.DataFrame) -> dict[str, Any]:
    enriched = add_mask_analytics_columns(df)
    labels = ["player", "referee", "unknown"]
    counts = _count_by_label(_text(enriched, "role_label", "unknown"), labels)
    masked_counts = _count_by_label(_text(enriched, "masked_role_label", "unknown"), labels)
    role_score = _numeric(enriched, "role_score")
    if role_score.isna().all():
        role_score = _numeric(enriched, "masked_role_score")
    confidence_values = role_score.dropna()
    return {
        "total_rows": int(len(enriched)),
        "player_count": counts.get("player", 0),
        "referee_count": counts.get("referee", 0),
        "unknown_count": counts.get("unknown", 0),
        "counts": counts,
        "masked_counts": masked_counts,
        "average_confidence": _mean(role_score),
        "min_confidence": _safe_float(confidence_values.min()) if not confidence_values.empty else None,
        "max_confidence": _safe_float(confidence_values.max()) if not confidence_values.empty else None,
    }
