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


def contiguous_spans(df: pd.DataFrame, flag: pd.Series) -> list[pd.DataFrame]:
    spans: list[pd.DataFrame] = []
    start = None
    values = flag.fillna(False).tolist()
    for index, is_on in enumerate(values):
        if is_on and start is None:
            start = index
        if start is not None and (not is_on or index == len(values) - 1):
            end = index - 1 if not is_on else index
            spans.append(df.iloc[start : end + 1])
            start = None
    return spans


def detect_sprints(
    df: pd.DataFrame,
    speed_threshold_km_h: float = 25.0,
    min_duration_sec: float = 1.0,
    fps: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = df.copy()
    speed = pd.to_numeric(out.get("speed_km_h", pd.Series(0.0, index=out.index)), errors="coerce").fillna(0.0)
    valid = (~_bool_series(out, "lost_flag")) & speed.ge(float(speed_threshold_km_h))
    dt = _time_delta(out, fps=fps)
    out["sprint_candidate_flag"] = valid
    out["sprint_flag"] = False

    events: list[dict[str, Any]] = []
    for span in contiguous_spans(out, valid):
        duration = float(dt.loc[span.index].sum())
        if duration < float(min_duration_sec):
            continue
        span_speed = speed.loc[span.index]
        distance = (
            pd.to_numeric(span.get("distance_from_prev_m", pd.Series(0.0, index=span.index)), errors="coerce")
            .fillna(0.0)
            .sum()
        )
        out.loc[span.index, "sprint_flag"] = True
        source_idx = span_speed.idxmax()
        events.append(
            {
                "start_frame": int(span["frame_index"].iloc[0]),
                "end_frame": int(span["frame_index"].iloc[-1]),
                "source_frame": int(out.loc[source_idx, "frame_index"]),
                "start_time_sec": float(span["time_sec"].iloc[0]) if "time_sec" in span else None,
                "end_time_sec": float(span["time_sec"].iloc[-1]) if "time_sec" in span else None,
                "duration_sec": duration,
                "distance_m": float(distance),
                "max_speed_km_h": float(span_speed.max()),
                "average_speed_km_h": float(span_speed.mean()),
            }
        )

    summary = {
        "speed_threshold_km_h": float(speed_threshold_km_h),
        "min_duration_sec": float(min_duration_sec),
        "sprint_count": int(len(events)),
        "total_sprint_duration_sec": float(sum(event["duration_sec"] for event in events)),
        "total_sprint_distance_m": float(sum(event["distance_m"] for event in events)),
        "max_sprint_speed_km_h": float(max((event["max_speed_km_h"] for event in events), default=0.0)),
        "average_sprint_speed_km_h": float(
            sum(event["average_speed_km_h"] for event in events) / len(events)
        )
        if events
        else 0.0,
        "events": events,
    }
    return out, summary
