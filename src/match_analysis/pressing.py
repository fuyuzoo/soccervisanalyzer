from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import choose_team_label, read_csv_or_empty, write_csv, write_json
from .visualization import save_pressing_graph


def pressing_phase(intensity: float) -> str:
    if intensity >= 0.75:
        return "high"
    if intensity >= 0.35:
        return "medium"
    if intensity >= 0.0:
        return "low"
    return "unknown"


def calculate_pressing(
    possession_csv: str | Path,
    all_tracks_csv: str | Path,
    output_csv: str | Path,
    report_json: str | Path,
    graph_png: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    possession = read_csv_or_empty(possession_csv)
    players = read_csv_or_empty(all_tracks_csv)
    if possession.empty or players.empty or not {"pitch_x_m", "pitch_y_m"}.issubset(players.columns):
        empty = pd.DataFrame()
        report = {"total_frames": 0, "notes": ["possession または all_tracks のpitch座標が不足しています。"]}
        write_csv(output_csv, empty)
        write_json(report_json, report)
        save_pressing_graph(empty, graph_png)
        return empty, report
    players = players.copy()
    players["effective_team_label"] = players.apply(choose_team_label, axis=1)
    rows: list[dict[str, Any]] = []
    for _, row in possession.iterrows():
        team = str(row.get("possession_team", "unknown"))
        if team not in {"team_a", "team_b"} or pd.isna(row.get("holder_track_id")):
            rows.append(
                {
                    "frame_index": int(row.get("frame_index", 0)),
                    "time_sec": float(row.get("time_sec", 0.0)),
                    "possession_team": team,
                    "nearest_defender_distance_m": np.nan,
                    "defenders_within_5m": 0,
                    "defenders_within_10m": 0,
                    "pressing_intensity": -1.0,
                    "pressing_phase": "unknown",
                }
            )
            continue
        frame_players = players[players["frame_index"].eq(int(row["frame_index"]))].copy()
        holder = frame_players[frame_players["track_id"].eq(int(float(row["holder_track_id"])))]
        opponents = frame_players[frame_players["effective_team_label"].isin(["team_a", "team_b"]) & frame_players["effective_team_label"].ne(team)]
        distance = np.nan
        within5 = 0
        within10 = 0
        intensity = -1.0
        if not holder.empty and not opponents.empty:
            hx = float(holder.iloc[0]["pitch_x_m"])
            hy = float(holder.iloc[0]["pitch_y_m"])
            d = np.sqrt((pd.to_numeric(opponents["pitch_x_m"], errors="coerce") - hx) ** 2 + (pd.to_numeric(opponents["pitch_y_m"], errors="coerce") - hy) ** 2)
            distance = float(d.min())
            within5 = int((d <= 5.0).sum())
            within10 = int((d <= 10.0).sum())
            intensity = float(min(1.0, within5 * 0.35 + within10 * 0.08 + max(0.0, 1.0 - distance / 12.0) * 0.35))
        rows.append(
            {
                "frame_index": int(row.get("frame_index", 0)),
                "time_sec": float(row.get("time_sec", 0.0)),
                "possession_team": team,
                "holder_track_id": int(float(row["holder_track_id"])),
                "nearest_defender_distance_m": distance,
                "defenders_within_5m": within5,
                "defenders_within_10m": within10,
                "pressing_intensity": intensity,
                "pressing_phase": pressing_phase(intensity),
            }
        )
    timeline = pd.DataFrame(rows)
    report = {
        "total_frames": int(len(timeline)),
        "average_pressing_intensity": float(timeline[timeline["pressing_intensity"] >= 0]["pressing_intensity"].mean()) if not timeline.empty and (timeline["pressing_intensity"] >= 0).any() else None,
        "phase_counts": timeline["pressing_phase"].value_counts().to_dict() if not timeline.empty else {},
    }
    write_csv(output_csv, timeline)
    write_json(report_json, report)
    save_pressing_graph(timeline, graph_png)
    return timeline, report

