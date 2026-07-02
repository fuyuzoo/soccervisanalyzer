from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from src.match_analysis.common import read_csv_or_empty, write_csv, write_json
from src.project.project_io import ensure_project_dirs, load_project
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="dataset event annotationsと解析結果をフレーム単位で対応づけます。")
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--max-frame-distance", type=int, default=25)
    return parser


def _nearest_row(df: pd.DataFrame, frame: int, max_distance: int) -> pd.Series | None:
    if df.empty or "frame_index" not in df.columns:
        return None
    frames = pd.to_numeric(df["frame_index"], errors="coerce")
    distances = (frames - frame).abs()
    if distances.dropna().empty:
        return None
    idx = distances.idxmin()
    if pd.isna(distances.loc[idx]) or int(distances.loc[idx]) > max_distance:
        return None
    return df.loc[idx]


def _nearest_player(players: pd.DataFrame, frame: int, ball_row: pd.Series | None) -> dict[str, Any]:
    if players.empty:
        return {"nearest_player": None, "nearest_player_distance": None}
    frame_players = players[players["frame_index"].eq(frame)].copy()
    if frame_players.empty:
        return {"nearest_player": None, "nearest_player_distance": None}
    if ball_row is None:
        return {"nearest_player": None, "nearest_player_distance": None}
    if {"ball_x_m", "ball_y_m"}.issubset(ball_row.index) and {"pitch_x_m", "pitch_y_m"}.issubset(frame_players.columns):
        bx, by = ball_row.get("ball_x_m"), ball_row.get("ball_y_m")
        px, py = "pitch_x_m", "pitch_y_m"
    else:
        bx = ball_row.get("ball_x_px", ball_row.get("ball_x"))
        by = ball_row.get("ball_y_px", ball_row.get("ball_y"))
        px, py = "foot_x_px", "foot_y_px"
        if px not in frame_players.columns:
            px, py = "foot_x", "foot_y"
    if pd.isna(bx) or pd.isna(by) or px not in frame_players.columns or py not in frame_players.columns:
        return {"nearest_player": None, "nearest_player_distance": None}
    dx = pd.to_numeric(frame_players[px], errors="coerce") - float(bx)
    dy = pd.to_numeric(frame_players[py], errors="coerce") - float(by)
    frame_players["event_ball_distance"] = np.sqrt(dx * dx + dy * dy)
    nearest = frame_players.sort_values("event_ball_distance").head(1)
    if nearest.empty:
        return {"nearest_player": None, "nearest_player_distance": None}
    row = nearest.iloc[0]
    return {
        "nearest_player": int(row["track_id"]) if pd.notna(row.get("track_id")) else None,
        "nearest_player_distance": float(row["event_ball_distance"]),
        "nearest_player_team": row.get("team_label", "unknown"),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    _project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    events = read_csv_or_empty(paths["soccernet_events_csv"])
    if events.empty:
        raise AppError(f"event annotation CSVが見つからないか空です: {paths['soccernet_events_csv']}")

    ball = read_csv_or_empty(paths["ball_tracks_csv"])
    players_path = paths["players_tracks_standardized_csv"] if paths["players_tracks_standardized_csv"].exists() else paths["all_tracks_csv"]
    players = read_csv_or_empty(players_path)
    possession = read_csv_or_empty(paths["possession_timeline_csv"])
    rows: list[dict[str, Any]] = []

    for _, event in events.iterrows():
        frame = event.get("event_frame")
        if pd.isna(frame):
            time_sec = event.get("event_time_sec")
            fps = None
            if not possession.empty and "time_sec" in possession.columns and "frame_index" in possession.columns:
                valid = possession[["frame_index", "time_sec"]].dropna()
                if len(valid) > 1:
                    fps = float(valid["frame_index"].diff().median() / valid["time_sec"].diff().median())
            frame = int(round(float(time_sec) * fps)) if fps and time_sec is not None and not pd.isna(time_sec) else -1
        frame = int(frame)
        ball_row = _nearest_row(ball, frame, args.max_frame_distance)
        possession_row = _nearest_row(possession, frame, args.max_frame_distance)
        nearest = _nearest_player(players, frame, ball_row)
        rows.append(
            {
                "event_time_sec": event.get("event_time_sec"),
                "event_frame": frame,
                "event_type": event.get("event_type", event.get("label", "unknown")),
                "nearest_ball_frame": int(ball_row["frame_index"]) if ball_row is not None and pd.notna(ball_row.get("frame_index")) else None,
                "nearest_ball_x": ball_row.get("ball_x_m", ball_row.get("ball_x_px", ball_row.get("ball_x"))) if ball_row is not None else None,
                "nearest_ball_y": ball_row.get("ball_y_m", ball_row.get("ball_y_px", ball_row.get("ball_y"))) if ball_row is not None else None,
                "nearest_player": nearest.get("nearest_player"),
                "nearest_player_team": nearest.get("nearest_player_team"),
                "nearest_player_distance": nearest.get("nearest_player_distance"),
                "possession_state": possession_row.get("possession_team") if possession_row is not None else None,
                "available_analysis_flags": ",".join(
                    flag
                    for flag, exists in {
                        "ball": ball_row is not None,
                        "players": not players.empty,
                        "possession": possession_row is not None,
                    }.items()
                    if exists
                ),
            }
        )
    aligned = pd.DataFrame(rows)
    report = {
        "event_count": int(len(events)),
        "aligned_count": int(len(aligned)),
        "ball_available_rate": float(aligned["nearest_ball_frame"].notna().mean()) if not aligned.empty else 0.0,
        "player_available_rate": float(aligned["nearest_player"].notna().mean()) if not aligned.empty else 0.0,
        "possession_available_rate": float(aligned["possession_state"].notna().mean()) if not aligned.empty else 0.0,
        "players_source": str(players_path),
    }
    write_csv(paths["event_alignment_csv"], aligned)
    write_json(paths["event_alignment_report_json"], report)
    return report


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(f"event alignment: events={report.get('event_count')} aligned={report.get('aligned_count')}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"event alignmentに失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
