from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


THIRD_LABELS = ["Defensive Third", "Middle Third", "Attacking Third"]
LANE_LABELS = ["Left", "Center", "Right"]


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


def assign_pitch_zones(
    df: pd.DataFrame,
    pitch_width_m: float,
    pitch_height_m: float,
    attack_direction: str = "left_to_right",
) -> pd.DataFrame:
    out = df.copy()
    x = pd.to_numeric(out.get("pitch_x_m"), errors="coerce")
    y = pd.to_numeric(out.get("pitch_y_m"), errors="coerce")
    if attack_direction == "right_to_left":
        x_for_third = float(pitch_width_m) - x
    else:
        x_for_third = x

    third_bins = [-np.inf, pitch_width_m / 3.0, pitch_width_m * 2.0 / 3.0, np.inf]
    lane_bins = [-np.inf, pitch_height_m / 3.0, pitch_height_m * 2.0 / 3.0, np.inf]
    out["pitch_third"] = pd.cut(x_for_third, bins=third_bins, labels=THIRD_LABELS).astype("object")
    out["pitch_lane"] = pd.cut(y, bins=lane_bins, labels=LANE_LABELS).astype("object")

    valid = x.notna() & y.notna() & (~_bool_series(out, "lost_flag"))
    out.loc[~valid, ["pitch_third", "pitch_lane"]] = None
    out["pitch_zone"] = out["pitch_third"].fillna("Unknown") + " - " + out["pitch_lane"].fillna("Unknown")
    out.loc[~valid, "pitch_zone"] = "Unknown"
    return out


def zone_statistics(
    df: pd.DataFrame,
    pitch_width_m: float,
    pitch_height_m: float,
    attack_direction: str = "left_to_right",
    fps: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    zoned = assign_pitch_zones(df, pitch_width_m, pitch_height_m, attack_direction)
    dt = _time_delta(zoned, fps=fps)
    valid = zoned["pitch_zone"].ne("Unknown")
    total_valid_time = float(dt[valid].sum())

    zones: dict[str, dict[str, Any]] = {}
    ordered_zone_names = [f"{third} - {lane}" for third in THIRD_LABELS for lane in LANE_LABELS]
    for zone_name in ordered_zone_names:
        mask = valid & zoned["pitch_zone"].eq(zone_name)
        dwell_time = float(dt[mask].sum())
        zones[zone_name] = {
            "dwell_time_sec": dwell_time,
            "dwell_rate": float(dwell_time / total_valid_time) if total_valid_time > 0 else 0.0,
            "frame_count": int(mask.sum()),
        }

    zone_series = zoned.loc[valid, "pitch_zone"].reset_index(drop=True)
    transition_count = int((zone_series != zone_series.shift(1)).sum() - 1) if len(zone_series) > 1 else 0
    transition_count = max(0, transition_count)
    transition_pairs: dict[str, int] = {}
    previous = None
    for zone_name in zone_series:
        if previous is not None and zone_name != previous:
            key = f"{previous} -> {zone_name}"
            transition_pairs[key] = transition_pairs.get(key, 0) + 1
        previous = zone_name

    summary = {
        "pitch_width_m": float(pitch_width_m),
        "pitch_height_m": float(pitch_height_m),
        "attack_direction": attack_direction,
        "total_valid_time_sec": total_valid_time,
        "zone_transition_count": transition_count,
        "transition_pairs": transition_pairs,
        "zones": zones,
        "most_occupied_zone": max(zones.items(), key=lambda item: item[1]["dwell_time_sec"])[0] if zones else None,
    }
    return zoned, summary
