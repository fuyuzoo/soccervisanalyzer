from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import choose_team_label, read_csv_or_empty, write_csv, write_json
from .visualization import save_formation_map, save_team_shape_graph


def _rough_formation(player_count: int, width: float, length: float) -> str:
    if player_count < 7:
        return "unknown"
    ratio = width / max(length, 1e-6)
    if ratio > 1.2:
        return "4-4-2"
    if ratio > 0.85:
        return "4-3-3"
    if player_count >= 9:
        return "3-5-2"
    return "unknown"


def analyze_team_shape(
    all_tracks_csv: str | Path,
    output_csv: str | Path,
    report_json: str | Path,
    formation_map_png: str | Path,
    team_shape_graph_png: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    all_tracks = read_csv_or_empty(all_tracks_csv)
    if all_tracks.empty or not {"frame_index", "pitch_x_m", "pitch_y_m"}.issubset(all_tracks.columns):
        empty = pd.DataFrame()
        report = {"total_frames": 0, "notes": ["all_tracks.csv が空、またはpitch座標がありません。"]}
        write_csv(output_csv, empty)
        write_json(report_json, report)
        save_formation_map(empty, formation_map_png)
        save_team_shape_graph(empty, team_shape_graph_png)
        return empty, report
    all_tracks = all_tracks.copy()
    all_tracks["effective_team_label"] = all_tracks.apply(choose_team_label, axis=1)
    rows: list[dict[str, Any]] = []
    for (frame_index, team), group in all_tracks[all_tracks["effective_team_label"].isin(["team_a", "team_b"])].groupby(["frame_index", "effective_team_label"]):
        valid = group.dropna(subset=["pitch_x_m", "pitch_y_m"])
        if valid.empty:
            continue
        xs = pd.to_numeric(valid["pitch_x_m"], errors="coerce")
        ys = pd.to_numeric(valid["pitch_y_m"], errors="coerce")
        width = float(ys.max() - ys.min()) if len(ys) else 0.0
        length = float(xs.max() - xs.min()) if len(xs) else 0.0
        compactness = float(np.sqrt(width * width + length * length))
        rows.append(
            {
                "frame_index": int(frame_index),
                "time_sec": float(valid["time_sec"].iloc[0]) if "time_sec" in valid.columns else 0.0,
                "team_label": str(team),
                "player_count": int(valid["track_id"].nunique()) if "track_id" in valid.columns else int(len(valid)),
                "centroid_x_m": float(xs.mean()),
                "centroid_y_m": float(ys.mean()),
                "team_width_m": width,
                "team_length_m": length,
                "compactness": compactness,
                "defensive_line_y": float(xs.min()),
                "attacking_line_y": float(xs.max()),
                "estimated_formation": _rough_formation(int(valid["track_id"].nunique()) if "track_id" in valid.columns else int(len(valid)), width, length),
                "confidence": float(min(1.0, max(0.0, (valid["track_id"].nunique() if "track_id" in valid.columns else len(valid)) / 10.0))),
            }
        )
    timeline = pd.DataFrame(rows)
    report = {
        "total_rows": int(len(timeline)),
        "team_a_frames": int(timeline["team_label"].eq("team_a").sum()) if not timeline.empty else 0,
        "team_b_frames": int(timeline["team_label"].eq("team_b").sum()) if not timeline.empty else 0,
        "average_compactness": float(timeline["compactness"].mean()) if not timeline.empty else None,
        "formations": timeline["estimated_formation"].value_counts().to_dict() if not timeline.empty else {},
    }
    write_csv(output_csv, timeline)
    write_json(report_json, report)
    save_formation_map(all_tracks, formation_map_png)
    save_team_shape_graph(timeline, team_shape_graph_png)
    return timeline, report

