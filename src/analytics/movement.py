from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd


ACTIVITY_SPEED_BANDS = {
    "standing": (0.0, 1.0),
    "walking": (1.0, 7.0),
    "jogging": (7.0, 14.0),
    "running": (14.0, 22.0),
    "sprint": (22.0, float("inf")),
}


def _bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    series = df[column]
    if series.dtype == bool:
        return series.fillna(False)
    return series.fillna(False).astype(str).str.lower().isin({"true", "1", "yes", "y"})


def _numeric(df: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def time_delta(df: pd.DataFrame, fps: float | None = None) -> pd.Series:
    if "time_sec" in df.columns:
        time_sec = _numeric(df, "time_sec")
        dt = time_sec.diff()
        median = dt[dt > 0].median()
        fallback = float(median) if pd.notna(median) and median > 0 else 1.0 / float(fps or 30.0)
        return dt.fillna(fallback).clip(lower=0.0)
    return pd.Series(1.0 / float(fps or 30.0), index=df.index)


def angle_difference_deg(current: pd.Series, previous: pd.Series) -> pd.Series:
    diff = (current - previous + 180.0) % 360.0 - 180.0
    return diff.abs()


def classify_activity(
    speed_km_h: float,
    acceleration_m_s2: float,
    direction_change_deg: float,
    heading_deg: float,
    previous_heading_deg: float,
    valid: bool,
) -> str:
    if not valid:
        return "Idle"
    if not np.isfinite(speed_km_h):
        return "Idle"
    if direction_change_deg >= 90.0 and speed_km_h >= 3.0:
        return "Sharp Turn"
    if acceleration_m_s2 >= 2.0 and speed_km_h >= 5.0:
        return "Acceleration"
    if acceleration_m_s2 <= -2.0 and speed_km_h >= 5.0:
        return "Deceleration"
    if np.isfinite(heading_deg) and np.isfinite(previous_heading_deg):
        heading_delta = (heading_deg - previous_heading_deg + 180.0) % 360.0 - 180.0
        if abs(heading_delta) >= 120.0 and speed_km_h >= 4.0:
            return "Back Pedal"
        if 45.0 <= abs(heading_delta) < 120.0 and speed_km_h >= 4.0:
            return "Side Step"
    if speed_km_h < 0.5:
        return "Idle"
    if speed_km_h < 1.0:
        return "Standing"
    if speed_km_h < 7.0:
        return "Walking"
    if speed_km_h < 14.0:
        return "Jogging"
    if speed_km_h < 22.0:
        return "Running"
    return "Sprint"


def add_movement_columns(df: pd.DataFrame, fps: float | None = None) -> pd.DataFrame:
    out = df.copy()
    valid = ~_bool_series(out, "lost_flag")
    x = _numeric(out, "pitch_x_m")
    y = _numeric(out, "pitch_y_m")
    dt = time_delta(out, fps=fps).replace(0.0, np.nan)

    dx = x.diff()
    dy = y.diff()
    heading = np.degrees(np.arctan2(dy, dx))
    heading = pd.Series(heading, index=out.index).where(dx.notna() & dy.notna())
    direction = (heading + 360.0) % 360.0
    direction_change = angle_difference_deg(direction, direction.shift(1))

    speed_m_s = _numeric(out, "speed_m_s")
    if speed_m_s.isna().all():
        speed_m_s = _numeric(out, "speed_km_h").fillna(0.0) / 3.6
    speed_km_h = _numeric(out, "speed_km_h").fillna(speed_m_s * 3.6)
    acceleration = speed_m_s.diff() / dt
    acceleration = acceleration.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    acceleration = acceleration.where(valid, 0.0)
    deceleration = acceleration.where(acceleration < 0.0, 0.0)

    previous_heading = direction.shift(1)
    activities = [
        classify_activity(
            float(speed_km_h.iloc[i]) if pd.notna(speed_km_h.iloc[i]) else np.nan,
            float(acceleration.iloc[i]) if pd.notna(acceleration.iloc[i]) else 0.0,
            float(direction_change.iloc[i]) if pd.notna(direction_change.iloc[i]) else 0.0,
            float(direction.iloc[i]) if pd.notna(direction.iloc[i]) else np.nan,
            float(previous_heading.iloc[i]) if pd.notna(previous_heading.iloc[i]) else np.nan,
            bool(valid.iloc[i]),
        )
        for i in range(len(out))
    ]

    out["heading_deg"] = direction
    out["direction_deg"] = direction
    out["direction_change_deg"] = direction_change.fillna(0.0).where(valid, 0.0)
    out["turning_angle_deg"] = out["direction_change_deg"]
    out["acceleration_m_s2"] = acceleration
    out["deceleration_m_s2"] = deceleration
    out["activity"] = activities
    out["movement_activity"] = activities
    out["is_stop"] = valid & speed_km_h.lt(1.0)
    out["is_walking"] = valid & speed_km_h.ge(1.0) & speed_km_h.lt(7.0)
    out["is_jogging"] = valid & speed_km_h.ge(7.0) & speed_km_h.lt(14.0)
    out["is_running"] = valid & speed_km_h.ge(14.0) & speed_km_h.lt(22.0)
    out["is_sprinting"] = valid & speed_km_h.ge(22.0)
    out["is_accelerating"] = valid & acceleration.ge(2.0)
    out["is_decelerating"] = valid & acceleration.le(-2.0)
    out["is_sharp_turn"] = valid & out["direction_change_deg"].ge(45.0)
    return out


def summarize_speed_profile(df: pd.DataFrame, fps: float | None = None) -> dict[str, Any]:
    valid = ~_bool_series(df, "lost_flag")
    speed = _numeric(df, "speed_km_h").where(valid).dropna()
    bins = [0, 1, 7, 14, 22, 30, 40, float("inf")]
    labels = ["0-1", "1-7", "7-14", "14-22", "22-30", "30-40", "40+"]
    histogram = {label: 0 for label in labels}
    if not speed.empty:
        bucketed = pd.cut(speed, bins=bins, labels=labels, right=False)
        histogram.update({str(k): int(v) for k, v in bucketed.value_counts().sort_index().items()})
    total = max(1, len(speed))
    return {
        "mean_speed_km_h": float(speed.mean()) if not speed.empty else 0.0,
        "median_speed_km_h": float(speed.median()) if not speed.empty else 0.0,
        "max_speed_km_h": float(speed.max()) if not speed.empty else 0.0,
        "p95_speed_km_h": float(speed.quantile(0.95)) if not speed.empty else 0.0,
        "p99_speed_km_h": float(speed.quantile(0.99)) if not speed.empty else 0.0,
        "walking_rate": float(((speed >= 1.0) & (speed < 7.0)).sum() / total),
        "jogging_rate": float(((speed >= 7.0) & (speed < 14.0)).sum() / total),
        "running_rate": float(((speed >= 14.0) & (speed < 22.0)).sum() / total),
        "sprint_rate": float((speed >= 22.0).sum() / total),
        "speed_histogram": histogram,
        "fps": fps,
    }


def summarize_movement(df: pd.DataFrame, fps: float | None = None) -> dict[str, Any]:
    valid = ~_bool_series(df, "lost_flag")
    dt = time_delta(df, fps=fps)
    acceleration = _numeric(df, "acceleration_m_s2").where(valid).dropna()
    direction_change = _numeric(df, "direction_change_deg").where(valid).fillna(0.0)
    activity = df.get("movement_activity", df.get("activity", pd.Series("Idle", index=df.index))).astype(str)

    stop_flags = df.get("is_stop", pd.Series(False, index=df.index)).astype(bool)
    previous_stop_flags = stop_flags.shift(1, fill_value=False).astype(bool)
    stop_start = stop_flags & (~previous_stop_flags)
    thresholds = [15, 30, 45, 90, 120, 180]
    direction_stats = {f"over_{threshold}_deg": int((direction_change >= threshold).sum()) for threshold in thresholds}
    activity_counts = {str(k): int(v) for k, v in activity.value_counts().items()}
    activity_time = {
        str(name): float(dt[activity.eq(name)].sum())
        for name in sorted(activity.dropna().unique())
    }
    return {
        "average_acceleration_m_s2": float(acceleration.mean()) if not acceleration.empty else 0.0,
        "peak_acceleration_m_s2": float(acceleration.max()) if not acceleration.empty else 0.0,
        "peak_deceleration_m_s2": float(acceleration.min()) if not acceleration.empty else 0.0,
        "stop_count": int(stop_start.sum()),
        "walking_frame_count": int(df.get("is_walking", pd.Series(False, index=df.index)).sum()),
        "jogging_frame_count": int(df.get("is_jogging", pd.Series(False, index=df.index)).sum()),
        "running_frame_count": int(df.get("is_running", pd.Series(False, index=df.index)).sum()),
        "sprinting_frame_count": int(df.get("is_sprinting", pd.Series(False, index=df.index)).sum()),
        "acceleration_event_count": int(df.get("is_accelerating", pd.Series(False, index=df.index)).sum()),
        "deceleration_event_count": int(df.get("is_decelerating", pd.Series(False, index=df.index)).sum()),
        "direction_change_count": int((direction_change >= 30.0).sum()),
        "sharp_turn_count": int((direction_change >= 45.0).sum()),
        "direction_change_angle_bins": direction_stats,
        "activity_counts": activity_counts,
        "activity_time_sec": activity_time,
    }


def calculate_fatigue_index(df: pd.DataFrame, movement_summary: dict[str, Any], speed_profile: dict[str, Any]) -> dict[str, Any]:
    valid_count = max(1, int((~_bool_series(df, "lost_flag")).sum()))
    sprint_ratio = float(speed_profile.get("sprint_rate") or 0.0)
    running_ratio = float(speed_profile.get("running_rate") or 0.0)
    accel_rate = float(movement_summary.get("acceleration_event_count", 0) / valid_count)
    decel_rate = float(movement_summary.get("deceleration_event_count", 0) / valid_count)
    stop_rate = float(movement_summary.get("stop_count", 0) / valid_count)
    raw = 100.0 * (0.35 * sprint_ratio + 0.25 * running_ratio + 0.18 * accel_rate + 0.12 * decel_rate + 0.10 * stop_rate)
    index = float(np.clip(raw, 0.0, 100.0))
    return {
        "fatigue_index": index,
        "components": {
            "sprint_ratio": sprint_ratio,
            "running_ratio": running_ratio,
            "acceleration_rate": accel_rate,
            "deceleration_rate": decel_rate,
            "stop_rate": stop_rate,
        },
        "interpretation": "low" if index < 25 else "moderate" if index < 55 else "high",
    }


def position_stability(df: pd.DataFrame, position_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    valid = (~_bool_series(df, "lost_flag")) & _numeric(df, "pitch_x_m").notna() & _numeric(df, "pitch_y_m").notna()
    x = _numeric(df, "pitch_x_m").where(valid).dropna()
    y = _numeric(df, "pitch_y_m").where(valid).dropna()
    zones = df.get("pitch_zone", pd.Series("Unknown", index=df.index)).where(valid).dropna().astype(str)
    zone_counts = zones.value_counts()
    total = max(1, int(zone_counts.sum()))
    dominant_rate = float(zone_counts.iloc[0] / total) if not zone_counts.empty else 0.0
    zone_variance = float(1.0 - dominant_rate)
    role_confidence = None
    if position_summary:
        role_confidence = position_summary.get("confidence") or position_summary.get("position_confidence")
    stability = float(np.clip((role_confidence if role_confidence is not None else dominant_rate) * (1.0 - zone_variance / 2.0), 0.0, 1.0))
    return {
        "position_confidence": role_confidence,
        "zone_variance": zone_variance,
        "role_stability": stability,
        "average_x_m": float(x.mean()) if not x.empty else None,
        "average_y_m": float(y.mean()) if not y.empty else None,
        "heat_center": {
            "x_m": float(x.mean()) if not x.empty else None,
            "y_m": float(y.mean()) if not y.empty else None,
        },
        "dominant_zone": str(zone_counts.index[0]) if not zone_counts.empty else None,
        "dominant_zone_rate": dominant_rate,
    }


def zone_transition_report(df: pd.DataFrame, fps: float | None = None) -> dict[str, Any]:
    zone = df.get("pitch_zone", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    valid_zone = zone[zone.ne("Unknown")].reset_index(drop=True)
    zones = sorted(valid_zone.unique().tolist())
    matrix = {src: {dst: 0 for dst in zones} for src in zones}
    edges: Counter[tuple[str, str]] = Counter()
    previous = None
    for current in valid_zone:
        if previous is not None and current != previous:
            matrix.setdefault(previous, {}).setdefault(current, 0)
            matrix[previous][current] += 1
            edges[(previous, current)] += 1
        previous = current
    dt = time_delta(df, fps=fps)
    dwell = {
        name: float(dt[zone.eq(name)].sum())
        for name in zones
    }
    busiest = [f"{src} -> {dst}" for (src, dst), _count in edges.most_common(5)]
    return {
        "zone_transition_count": int(sum(edges.values())),
        "zones": zones,
        "transition_matrix": matrix,
        "top_transitions": [
            {"from": src, "to": dst, "count": int(count)}
            for (src, dst), count in edges.most_common(10)
        ],
        "most_moved_transitions": busiest,
        "dwell_time_sec": dwell,
    }


def movement_network(zone_transition: dict[str, Any]) -> dict[str, Any]:
    dwell = zone_transition.get("dwell_time_sec", {})
    nodes = [
        {"id": zone, "label": zone, "dwell_time_sec": float(dwell.get(zone, 0.0))}
        for zone in zone_transition.get("zones", [])
    ]
    edges = [
        {"source": item["from"], "target": item["to"], "weight": int(item["count"])}
        for item in zone_transition.get("top_transitions", [])
    ]
    return {"nodes": nodes, "edges": edges}


def movement_timeline(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "frame_index",
        "time_sec",
        "speed_km_h",
        "speed_m_s",
        "acceleration_m_s2",
        "direction_deg",
        "heading_deg",
        "direction_change_deg",
        "activity",
        "pitch_zone",
        "estimated_position",
    ]
    out = pd.DataFrame(index=df.index)
    for column in columns:
        if column in df.columns:
            out[column] = df[column]
    if "pitch_zone" in out.columns:
        out["zone"] = out["pitch_zone"]
    if "estimated_position" in out.columns:
        out["position"] = out["estimated_position"]
    return out
