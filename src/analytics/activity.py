from __future__ import annotations

from typing import Any

import pandas as pd


def _bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    series = df[column]
    if series.dtype == bool:
        return series.fillna(False)
    return series.fillna(False).astype(str).str.lower().isin({"true", "1", "yes", "y"})


def _time_delta(df: pd.DataFrame, fps: float | None = None) -> pd.Series:
    if "time_sec" in df.columns:
        time_sec = pd.to_numeric(df["time_sec"], errors="coerce")
        dt = time_sec.diff()
        median = dt[dt > 0].median()
        fallback = float(median) if pd.notna(median) and median > 0 else 1.0 / float(fps or 30.0)
        return dt.fillna(fallback).clip(lower=0.0)
    return pd.Series(1.0 / float(fps or 30.0), index=df.index)


def activity_report(
    df: pd.DataFrame,
    low_speed_threshold_km_h: float = 7.0,
    high_intensity_threshold_km_h: float = 19.8,
    stop_threshold_km_h: float = 1.0,
    fps: float | None = None,
) -> dict[str, Any]:
    valid = ~_bool_series(df, "lost_flag")
    speed = pd.to_numeric(df.get("speed_km_h", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    distance = pd.to_numeric(df.get("distance_from_prev_m", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    dt = _time_delta(df, fps=fps)

    stopped = valid & speed.le(stop_threshold_km_h)
    low = valid & speed.gt(stop_threshold_km_h) & speed.lt(low_speed_threshold_km_h)
    medium = valid & speed.ge(low_speed_threshold_km_h) & speed.lt(high_intensity_threshold_km_h)
    high = valid & speed.ge(high_intensity_threshold_km_h)

    total_distance = float(distance[valid].sum())
    active_time = float(dt[valid].sum())
    return {
        "total_distance_m": total_distance,
        "high_intensity_distance_m": float(distance[high].sum()),
        "low_intensity_distance_m": float(distance[low].sum()),
        "medium_intensity_distance_m": float(distance[medium].sum()),
        "stopped_distance_m": float(distance[stopped].sum()),
        "stopped_time_sec": float(dt[stopped].sum()),
        "low_intensity_time_sec": float(dt[low].sum()),
        "medium_intensity_time_sec": float(dt[medium].sum()),
        "high_intensity_time_sec": float(dt[high].sum()),
        "active_time_sec": active_time,
        "average_speed_km_h": float(speed[valid].mean()) if valid.any() else 0.0,
        "max_speed_km_h": float(speed[valid].max()) if valid.any() else 0.0,
        "thresholds": {
            "stop_threshold_km_h": float(stop_threshold_km_h),
            "low_speed_threshold_km_h": float(low_speed_threshold_km_h),
            "high_intensity_threshold_km_h": float(high_intensity_threshold_km_h),
        },
    }
