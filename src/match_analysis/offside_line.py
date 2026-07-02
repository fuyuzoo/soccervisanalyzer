from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import choose_team_label, read_csv_or_empty, write_csv, write_json
from .visualization import save_offside_preview


def estimate_offside_line(
    all_tracks_csv: str | Path,
    ball_tracks_csv: str | Path,
    output_csv: str | Path,
    preview_png: str | Path,
    report_json: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    players = read_csv_or_empty(all_tracks_csv)
    ball = read_csv_or_empty(ball_tracks_csv)
    if players.empty or not {"pitch_x_m", "pitch_y_m"}.issubset(players.columns):
        empty = pd.DataFrame()
        report = {"total_frames": 0, "notes": ["all_tracks.csv にpitch座標が不足しています。"]}
        write_csv(output_csv, empty)
        write_json(report_json, report)
        save_offside_preview(empty, preview_png)
        return empty, report
    players = players.copy()
    players["effective_team_label"] = players.apply(choose_team_label, axis=1)
    ball_by_frame = ball.set_index("frame_index") if not ball.empty and "frame_index" in ball.columns else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for frame_index, group in players[players["effective_team_label"].isin(["team_a", "team_b"])].groupby("frame_index"):
        row: dict[str, Any] = {"frame_index": int(frame_index), "time_sec": float(group["time_sec"].iloc[0]) if "time_sec" in group.columns else 0.0}
        ball_x = np.nan
        if not ball_by_frame.empty and frame_index in ball_by_frame.index and "ball_pitch_x_m" in ball_by_frame.columns:
            value = ball_by_frame.loc[frame_index, "ball_pitch_x_m"]
            if isinstance(value, pd.Series):
                value = value.iloc[0]
            ball_x = float(value) if pd.notna(value) else np.nan
        for team in ["team_a", "team_b"]:
            defenders = group[group["effective_team_label"].eq(team)].dropna(subset=["pitch_x_m"])
            line = np.nan
            confidence = 0.0
            if len(defenders) >= 2:
                xs = sorted(pd.to_numeric(defenders["pitch_x_m"], errors="coerce").dropna().tolist())
                if team == "team_a":
                    line = float(xs[-2])
                else:
                    line = float(xs[1])
                confidence = float(min(1.0, len(defenders) / 10.0))
                if pd.notna(ball_x):
                    confidence *= 0.9
            row[f"{team}_offside_line_x_m"] = line
            row[f"{team}_confidence"] = confidence
        rows.append(row)
    timeline = pd.DataFrame(rows)
    avg_conf = []
    for col in ["team_a_confidence", "team_b_confidence"]:
        if col in timeline.columns:
            avg_conf.append(float(timeline[col].mean()))
    report = {
        "total_frames": int(len(timeline)),
        "average_confidence": float(np.mean(avg_conf)) if avg_conf else 0.0,
        "notes": ["研究用MVPです。正確なオフサイド判定ではなく、可視化候補として扱ってください。"],
    }
    write_csv(output_csv, timeline)
    write_json(report_json, report)
    save_offside_preview(timeline, preview_png)
    return timeline, report

