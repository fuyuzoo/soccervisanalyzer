from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import read_csv_or_empty, write_csv, write_json
from .visualization import save_pass_network


def detect_passes(
    possession_csv: str | Path,
    ball_tracks_csv: str | Path,
    output_csv: str | Path,
    network_json: str | Path,
    network_png: str | Path,
    report_json: str | Path,
    min_confidence: float = 0.25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    possession = read_csv_or_empty(possession_csv)
    ball = read_csv_or_empty(ball_tracks_csv)
    events: list[dict[str, Any]] = []
    if not possession.empty:
        valid = possession[possession["possession_team"].isin(["team_a", "team_b"])].copy()
        valid = valid[pd.to_numeric(valid.get("holder_track_id"), errors="coerce").notna()]
        previous = None
        for _, row in valid.iterrows():
            current = row
            if previous is not None:
                same_team = str(previous["possession_team"]) == str(current["possession_team"])
                changed_holder = int(previous["holder_track_id"]) != int(current["holder_track_id"])
                if same_team and changed_holder:
                    start_frame = int(previous["frame_index"])
                    end_frame = int(current["frame_index"])
                    segment = ball[(ball["frame_index"] >= start_frame) & (ball["frame_index"] <= end_frame)]
                    distance = np.nan
                    if {"ball_pitch_x_m", "ball_pitch_y_m"}.issubset(segment.columns) and len(segment.dropna(subset=["ball_pitch_x_m", "ball_pitch_y_m"])) >= 2:
                        pts = segment.dropna(subset=["ball_pitch_x_m", "ball_pitch_y_m"])
                        p0 = pts.iloc[0]
                        p1 = pts.iloc[-1]
                        distance = float(np.hypot(float(p1["ball_pitch_x_m"]) - float(p0["ball_pitch_x_m"]), float(p1["ball_pitch_y_m"]) - float(p0["ball_pitch_y_m"])))
                    confidence = float(min(1.0, (float(previous.get("confidence", 0.0)) + float(current.get("confidence", 0.0))) / 2.0))
                    event_type = "completed_pass" if confidence >= min_confidence and (pd.isna(distance) or distance >= 1.0) else "pass_candidate"
                    events.append(
                        {
                            "start_frame": start_frame,
                            "end_frame": end_frame,
                            "from_track_id": int(previous["holder_track_id"]),
                            "to_track_id": int(current["holder_track_id"]),
                            "team_label": str(current["possession_team"]),
                            "pass_distance_m": distance,
                            "confidence": confidence,
                            "event_type": event_type,
                        }
                    )
            previous = current
    events_df = pd.DataFrame(events)
    edge_counts: Counter[tuple[str, str]] = Counter()
    if not events_df.empty:
        for _, event in events_df.iterrows():
            edge_counts[(str(event["from_track_id"]), str(event["to_track_id"]))] += 1
    nodes = sorted(set([node for edge in edge_counts for node in edge]))
    network = {
        "nodes": [{"id": node, "label": node} for node in nodes],
        "edges": [{"source": src, "target": dst, "weight": int(weight)} for (src, dst), weight in edge_counts.items()],
    }
    report = {
        "pass_event_count": int(len(events_df)),
        "completed_pass_count": int(events_df["event_type"].eq("completed_pass").sum()) if not events_df.empty else 0,
        "candidate_count": int(events_df["event_type"].eq("pass_candidate").sum()) if not events_df.empty else 0,
        "min_confidence": min_confidence,
    }
    write_csv(output_csv, events_df)
    write_json(network_json, network)
    write_json(report_json, report)
    save_pass_network(network, network_png)
    return events_df, report

