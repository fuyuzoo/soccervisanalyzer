from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import choose_team_label, read_csv_or_empty, write_csv, write_json
from .visualization import save_possession_graph


def _distance_summary(values: pd.Series) -> dict[str, float | None]:
    distances = pd.to_numeric(values, errors="coerce").dropna()
    if distances.empty:
        return {
            "nearest_player_distance_mean": None,
            "nearest_player_distance_median": None,
            "nearest_player_distance_p75": None,
            "nearest_player_distance_p90": None,
            "nearest_player_distance_max": None,
        }
    return {
        "nearest_player_distance_mean": float(distances.mean()),
        "nearest_player_distance_median": float(distances.median()),
        "nearest_player_distance_p75": float(distances.quantile(0.75)),
        "nearest_player_distance_p90": float(distances.quantile(0.90)),
        "nearest_player_distance_max": float(distances.max()),
    }


def estimate_possession(
    ball_tracks_csv: str | Path,
    all_tracks_csv: str | Path,
    output_csv: str | Path,
    report_json: str | Path,
    graph_png: str | Path,
    max_possession_distance_m: float = 10.0,
    max_possession_distance_px: float = 160.0,
    contested_margin_m: float = 1.5,
    contested_margin_px: float = 35.0,
    smoothing_window: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ball = read_csv_or_empty(ball_tracks_csv)
    players = read_csv_or_empty(all_tracks_csv)
    if ball.empty:
        timeline = pd.DataFrame(columns=["frame_index", "time_sec", "possession_team", "holder_track_id", "distance_m", "confidence"])
        report = {"total_frames": 0, "unknown_rate": 1.0, "coordinate_system_used": "none", "notes": ["ball_tracks.csv が空です。"]}
        write_csv(output_csv, timeline)
        write_json(report_json, report)
        save_possession_graph(timeline, graph_png, threshold=max_possession_distance_m, coordinate_system="none")
        return timeline, report

    rows: list[dict[str, Any]] = []
    players = players.copy()
    if not players.empty:
        players["effective_team_label"] = players.apply(choose_team_label, axis=1)

    pitch_mode_available = (
        {"ball_x_m", "ball_y_m"}.issubset(ball.columns)
        and {"pitch_x_m", "pitch_y_m"}.issubset(players.columns)
        and ball["ball_x_m"].notna().any()
        and players["pitch_x_m"].notna().any()
        and players["pitch_y_m"].notna().any()
    )
    if pitch_mode_available:
        ball_x_col, ball_y_col = "ball_x_m", "ball_y_m"
        player_x_col, player_y_col = "pitch_x_m", "pitch_y_m"
        coordinate_system_used = "pitch_m"
        max_distance = float(max_possession_distance_m)
        contested_margin = float(contested_margin_m)
    else:
        ball_x_col = "ball_x_px" if "ball_x_px" in ball.columns else "ball_x"
        ball_y_col = "ball_y_px" if "ball_y_px" in ball.columns else "ball_y"
        player_x_col, player_y_col = "foot_x", "foot_y"
        coordinate_system_used = "image_px"
        max_distance = float(max_possession_distance_px)
        contested_margin = float(contested_margin_px)
    distance_column = "distance_m" if coordinate_system_used == "pitch_m" else "distance_px"

    for _, ball_row in ball.iterrows():
        frame_index = int(ball_row.get("frame_index", 0))
        time_sec = float(ball_row.get("time_sec", 0.0))
        detected = str(ball_row.get("detected_flag", False)).lower() in {"true", "1", "yes", "y"}
        ball_x = ball_row.get(ball_x_col)
        ball_y = ball_row.get(ball_y_col)
        team = "unknown"
        holder = None
        distance = np.nan
        confidence = 0.0
        unknown_reason = ""

        if not detected or pd.isna(ball_x) or pd.isna(ball_y):
            unknown_reason = "no_ball"
        elif players.empty or player_x_col not in players.columns or player_y_col not in players.columns:
            unknown_reason = "no_player"
        else:
            frame_players = players[players["frame_index"].eq(frame_index)].copy()
            frame_players = frame_players[frame_players["effective_team_label"].isin(["team_a", "team_b"])]
            if frame_players.empty:
                unknown_reason = "no_player"
            else:
                dx = pd.to_numeric(frame_players[player_x_col], errors="coerce") - float(ball_x)
                dy = pd.to_numeric(frame_players[player_y_col], errors="coerce") - float(ball_y)
                frame_players["ball_distance"] = np.sqrt(dx * dx + dy * dy)
                nearest = frame_players.sort_values("ball_distance").head(2)
                first = nearest.iloc[0]
                distance = float(first["ball_distance"])
                holder = int(first["track_id"]) if pd.notna(first.get("track_id")) else None
                if distance <= max_distance:
                    if len(nearest) > 1 and abs(float(nearest.iloc[1]["ball_distance"]) - distance) <= contested_margin:
                        team = "contested"
                        confidence = 0.45
                    else:
                        team = str(first["effective_team_label"])
                        confidence = max(0.1, min(1.0, 1.0 - distance / max_distance))
                else:
                    unknown_reason = "distance"
                    confidence = 0.1

        rows.append(
            {
                "frame_index": frame_index,
                "time_sec": time_sec,
                "possession_team_raw": team,
                "possession_team": team,
                "holder_track_id": holder,
                "distance_m": distance if coordinate_system_used == "pitch_m" else np.nan,
                "distance_px": distance if coordinate_system_used == "image_px" else np.nan,
                "distance": distance,
                "distance_unit": "m" if coordinate_system_used == "pitch_m" else "px",
                "confidence": confidence,
                "source": "nearest_player",
                "unknown_reason": unknown_reason if team == "unknown" else "",
                "coordinate_system_used": coordinate_system_used,
                "ball_x_used": ball_x,
                "ball_y_used": ball_y,
            }
        )

    timeline = pd.DataFrame(rows)
    if smoothing_window > 1 and not timeline.empty:
        labels = timeline["possession_team"].tolist()
        half = smoothing_window // 2
        for i in range(len(labels)):
            window = labels[max(0, i - half) : min(len(labels), i + half + 1)]
            counts = pd.Series(window).value_counts()
            timeline.loc[i, "possession_team"] = str(counts.index[0])

    counts = timeline["possession_team"].value_counts().to_dict() if not timeline.empty else {}
    unknown_reasons = timeline.loc[timeline["possession_team"].eq("unknown"), "unknown_reason"].fillna("").value_counts().to_dict() if "unknown_reason" in timeline.columns and not timeline.empty else {}
    report = {
        "total_frames": int(len(timeline)),
        "counts": {str(k): int(v) for k, v in counts.items()},
        "unknown_rate": float(counts.get("unknown", 0) / len(timeline)) if len(timeline) else 1.0,
        "contested_rate": float(counts.get("contested", 0) / len(timeline)) if len(timeline) else 0.0,
        "max_possession_distance_m": float(max_possession_distance_m),
        "max_possession_distance_px": float(max_possession_distance_px),
        "smoothing_window": int(smoothing_window),
        "coordinate_system_used": coordinate_system_used,
        "ball_columns_used": [ball_x_col, ball_y_col],
        "player_columns_used": [player_x_col, player_y_col],
        "distance_column": distance_column,
        "unknown_due_to_distance_count": int(unknown_reasons.get("distance", 0)),
        "unknown_due_to_no_ball_count": int(unknown_reasons.get("no_ball", 0)),
        "unknown_due_to_no_player_count": int(unknown_reasons.get("no_player", 0)),
    }
    report.update(_distance_summary(timeline["distance"]))
    if report["unknown_rate"] > 0.7:
        report["notes"] = [
            "unknown率が高いです。unknown_reasonの内訳とnearest_player_distanceの分布を確認してください。",
            "固定カメラ/ホモグラフィ誤差がある場合、max_possession_distance_mを広げる検証が必要です。",
        ]

    write_csv(output_csv, timeline)
    write_json(report_json, report)
    save_possession_graph(timeline, graph_png, threshold=max_distance, coordinate_system=coordinate_system_used)
    return timeline, report
