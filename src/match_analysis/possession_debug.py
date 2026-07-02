from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import bool_series, choose_team_label, read_csv_or_empty, write_json

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


PITCH_WIDTH_M = 105.0
PITCH_HEIGHT_M = 68.0


def _safe_float(value: Any) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else float("nan")
    except Exception:
        return float("nan")


def _distance_stats(values: pd.Series) -> dict[str, float | None]:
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


def _matplotlib_unavailable(path: str | Path) -> bool:
    if plt is not None:
        return False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "matplotlib is not installed; possession debug image was not generated.\n",
        encoding="utf-8",
        newline="\n",
    )
    return True


def _select_coordinate_columns(ball: pd.DataFrame, players: pd.DataFrame) -> dict[str, Any]:
    pitch_available = (
        {"ball_x_m", "ball_y_m"}.issubset(ball.columns)
        and {"pitch_x_m", "pitch_y_m"}.issubset(players.columns)
        and ball["ball_x_m"].notna().any()
        and ball["ball_y_m"].notna().any()
        and players["pitch_x_m"].notna().any()
        and players["pitch_y_m"].notna().any()
    )
    if pitch_available:
        return {
            "coordinate_system_used": "pitch_m",
            "ball_x_col": "ball_x_m",
            "ball_y_col": "ball_y_m",
            "player_x_col": "pitch_x_m",
            "player_y_col": "pitch_y_m",
            "unit": "m",
        }
    ball_x_col = "ball_x_px" if "ball_x_px" in ball.columns else "ball_x"
    ball_y_col = "ball_y_px" if "ball_y_px" in ball.columns else "ball_y"
    return {
        "coordinate_system_used": "image_px",
        "ball_x_col": ball_x_col,
        "ball_y_col": ball_y_col,
        "player_x_col": "foot_x",
        "player_y_col": "foot_y",
        "unit": "px",
    }


def build_possession_debug_table(
    ball_tracks_csv: str | Path,
    all_tracks_csv: str | Path,
    threshold_m: float = 12.0,
    threshold_px: float = 160.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    ball = read_csv_or_empty(ball_tracks_csv)
    players = read_csv_or_empty(all_tracks_csv)
    if players.empty:
        players = pd.DataFrame()
    else:
        players = players.copy()
        players["effective_team_label"] = players.apply(choose_team_label, axis=1)

    columns = _select_coordinate_columns(ball, players)
    max_distance = float(threshold_m if columns["coordinate_system_used"] == "pitch_m" else threshold_px)
    rows: list[dict[str, Any]] = []

    if ball.empty:
        return pd.DataFrame(), ball, players, {**columns, "threshold": max_distance}

    detected_mask = bool_series(ball, "detected_flag")
    for _, ball_row in ball.iterrows():
        frame_index = int(ball_row.get("frame_index", 0))
        time_sec = _safe_float(ball_row.get("time_sec", 0.0))
        detected = bool(detected_mask.loc[ball_row.name])
        ball_x = _safe_float(ball_row.get(columns["ball_x_col"]))
        ball_y = _safe_float(ball_row.get(columns["ball_y_col"]))
        row: dict[str, Any] = {
            "frame_index": frame_index,
            "time_sec": time_sec,
            "ball_x": ball_x,
            "ball_y": ball_y,
            "detected_flag": detected,
            "possession_team": "unknown",
            "holder_track_id": None,
            "nearest_track_id": None,
            "nearest_team_label": "unknown",
            "nearest_distance": np.nan,
            "unknown_reason": "",
            "confidence": 0.0,
        }

        if not detected or not np.isfinite(ball_x) or not np.isfinite(ball_y):
            row["unknown_reason"] = "no_ball"
            rows.append(row)
            continue
        if players.empty or columns["player_x_col"] not in players.columns or columns["player_y_col"] not in players.columns:
            row["unknown_reason"] = "no_player"
            rows.append(row)
            continue

        frame_players = players[players["frame_index"].eq(frame_index)].copy()
        frame_players = frame_players[frame_players["effective_team_label"].isin(["team_a", "team_b"])]
        frame_players[columns["player_x_col"]] = pd.to_numeric(frame_players[columns["player_x_col"]], errors="coerce")
        frame_players[columns["player_y_col"]] = pd.to_numeric(frame_players[columns["player_y_col"]], errors="coerce")
        frame_players = frame_players.dropna(subset=[columns["player_x_col"], columns["player_y_col"]])
        if frame_players.empty:
            row["unknown_reason"] = "no_player"
            rows.append(row)
            continue

        dx = frame_players[columns["player_x_col"]] - ball_x
        dy = frame_players[columns["player_y_col"]] - ball_y
        frame_players["ball_distance"] = np.sqrt(dx * dx + dy * dy)
        nearest = frame_players.sort_values("ball_distance").iloc[0]
        distance = float(nearest["ball_distance"])
        row["nearest_distance"] = distance
        row["nearest_track_id"] = int(nearest["track_id"]) if pd.notna(nearest.get("track_id")) else None
        row["holder_track_id"] = row["nearest_track_id"] if distance <= max_distance else None
        row["nearest_team_label"] = str(nearest.get("effective_team_label") or "unknown")
        if distance <= max_distance:
            row["possession_team"] = row["nearest_team_label"]
            row["confidence"] = max(0.1, min(1.0, 1.0 - distance / max_distance))
        else:
            row["unknown_reason"] = "distance"
            row["confidence"] = 0.1
        rows.append(row)

    table = pd.DataFrame(rows)
    return table, ball, players, {**columns, "threshold": max_distance}


def _choose_frames(debug_df: pd.DataFrame, max_frames: int, mode: str) -> pd.DataFrame:
    if debug_df.empty:
        return debug_df
    finite = debug_df[pd.to_numeric(debug_df["nearest_distance"], errors="coerce").notna()].copy()
    if finite.empty:
        return debug_df.head(max_frames)

    max_frames = max(1, int(max_frames))
    if mode == "best":
        return finite.sort_values("nearest_distance").head(max_frames)
    if mode == "worst":
        return finite.sort_values("nearest_distance", ascending=False).head(max_frames)
    if mode == "every-n":
        indices = np.linspace(0, len(debug_df) - 1, min(max_frames, len(debug_df))).round().astype(int)
        return debug_df.iloc[sorted(set(indices))]

    groups: list[pd.DataFrame] = []
    each = max(2, max_frames // 4)
    groups.append(finite.sort_values("nearest_distance").head(each))
    groups.append(finite.sort_values("nearest_distance", ascending=False).head(each))
    unknown_distance = finite[finite["unknown_reason"].eq("distance")]
    if not unknown_distance.empty:
        groups.append(unknown_distance.sort_values("nearest_distance", ascending=False).head(each))
    possessed = finite[~finite["possession_team"].eq("unknown")]
    if not possessed.empty:
        groups.append(possessed.sort_values("confidence", ascending=False).head(each))
    selected = pd.concat(groups, ignore_index=True).drop_duplicates(subset=["frame_index"])
    if len(selected) < max_frames:
        fill = finite[~finite["frame_index"].isin(selected["frame_index"])].head(max_frames - len(selected))
        selected = pd.concat([selected, fill], ignore_index=True)
    return selected.sort_values("frame_index").head(max_frames)


def _draw_pitch_base(ax: Any, coordinate_system: str) -> None:
    if coordinate_system == "pitch_m":
        ax.set_xlim(0, PITCH_WIDTH_M)
        ax.set_ylim(PITCH_HEIGHT_M, 0)
        ax.set_aspect("equal", adjustable="box")
        ax.add_patch(plt.Rectangle((0, 0), PITCH_WIDTH_M, PITCH_HEIGHT_M, fill=False, color="#d1d5db", lw=1.2))
        ax.axvline(PITCH_WIDTH_M / 2, color="#9ca3af", lw=0.9, alpha=0.7)
        ax.add_patch(plt.Circle((PITCH_WIDTH_M / 2, PITCH_HEIGHT_M / 2), 9.15, fill=False, color="#9ca3af", lw=0.8, alpha=0.7))
        for x in (0, PITCH_WIDTH_M - 16.5):
            ax.add_patch(plt.Rectangle((x, (PITCH_HEIGHT_M - 40.32) / 2), 16.5, 40.32, fill=False, color="#9ca3af", lw=0.8))
        for x in (0, PITCH_WIDTH_M - 5.5):
            ax.add_patch(plt.Rectangle((x, (PITCH_HEIGHT_M - 18.32) / 2), 5.5, 18.32, fill=False, color="#9ca3af", lw=0.8))
        ax.set_xlabel("pitch x [m]")
        ax.set_ylabel("pitch y [m]")
    else:
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("image x [px]")
        ax.set_ylabel("image y [px]")
    ax.grid(True, alpha=0.2)


def _draw_debug_frame(
    frame_row: pd.Series,
    players: pd.DataFrame,
    columns: dict[str, Any],
    threshold: float,
    path: str | Path,
) -> None:
    if _matplotlib_unavailable(path):
        return
    frame_index = int(frame_row["frame_index"])
    frame_players = players[players["frame_index"].eq(frame_index)].copy()
    x_col = columns["player_x_col"]
    y_col = columns["player_y_col"]
    fig, ax = plt.subplots(figsize=(11, 7))
    _draw_pitch_base(ax, columns["coordinate_system_used"])

    colors = {"team_a": "#2f81f7", "team_b": "#f85149", "unknown": "#8b949e"}
    for team, color in colors.items():
        team_df = frame_players[frame_players.get("effective_team_label", pd.Series("", index=frame_players.index)).eq(team)]
        if not team_df.empty and x_col in team_df.columns and y_col in team_df.columns:
            ax.scatter(team_df[x_col], team_df[y_col], s=32, color=color, alpha=0.75, label=team)

    ball_x = _safe_float(frame_row.get("ball_x"))
    ball_y = _safe_float(frame_row.get("ball_y"))
    if np.isfinite(ball_x) and np.isfinite(ball_y):
        ax.scatter([ball_x], [ball_y], s=180, marker="*", color="#f59e0b", edgecolor="#111827", linewidth=0.8, label="ball")

    nearest_track_id = frame_row.get("nearest_track_id")
    nearest_df = pd.DataFrame()
    if pd.notna(nearest_track_id) and "track_id" in frame_players.columns:
        nearest_df = frame_players[frame_players["track_id"].eq(nearest_track_id)]
    if not nearest_df.empty:
        nx = _safe_float(nearest_df.iloc[0].get(x_col))
        ny = _safe_float(nearest_df.iloc[0].get(y_col))
        if np.isfinite(nx) and np.isfinite(ny):
            ax.scatter([nx], [ny], s=160, facecolors="none", edgecolors="#facc15", linewidths=2.5, label="nearest")
            if np.isfinite(ball_x) and np.isfinite(ball_y):
                ax.plot([ball_x, nx], [ball_y, ny], color="#facc15", lw=1.8, alpha=0.9)
                mid_x = (ball_x + nx) / 2
                mid_y = (ball_y + ny) / 2
                ax.text(mid_x, mid_y, f"{_safe_float(frame_row.get('nearest_distance')):.1f}{columns['unit']}", color="#111827", fontsize=9, bbox={"facecolor": "#facc15", "alpha": 0.85, "pad": 2})

    possession = str(frame_row.get("possession_team") or "unknown")
    reason = str(frame_row.get("unknown_reason") or "-")
    title = (
        f"frame {frame_index} / {frame_row.get('time_sec', 0):.2f}s | "
        f"possession={possession} | reason={reason} | threshold={threshold:g}{columns['unit']}"
    )
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_histogram(debug_df: pd.DataFrame, threshold: float, unit: str, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    distances = pd.to_numeric(debug_df.get("nearest_distance", pd.Series(dtype=float)), errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(10, 5))
    if not distances.empty:
        ax.hist(distances, bins=30, color="#58a6ff", alpha=0.8)
        ax.axvline(threshold, color="#f85149", lw=2, label=f"threshold {threshold:g}{unit}")
        ax.legend()
    ax.set_title("Possession nearest player distance")
    ax.set_xlabel(f"distance [{unit}]")
    ax.set_ylabel("frames")
    ax.grid(True, axis="y", alpha=0.25)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_distance_timeline(debug_df: pd.DataFrame, threshold: float, unit: str, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = pd.to_numeric(debug_df.get("time_sec", pd.Series(range(len(debug_df)))), errors="coerce")
    y = pd.to_numeric(debug_df.get("nearest_distance", pd.Series(dtype=float)), errors="coerce")
    ax.plot(x, y, color="#58a6ff", lw=1.4)
    ax.axhline(threshold, color="#f85149", lw=1.8, label=f"threshold {threshold:g}{unit}")
    unknown = debug_df.get("unknown_reason", pd.Series("", index=debug_df.index)).eq("distance")
    if unknown.any():
        ax.scatter(x[unknown], y[unknown], color="#f85149", s=12, alpha=0.75, label="unknown: distance")
    ax.set_title("Nearest player distance timeline")
    ax.set_xlabel("time [sec]")
    ax.set_ylabel(f"distance [{unit}]")
    ax.grid(True, alpha=0.25)
    ax.legend()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_contact_sheet(image_paths: list[Path], path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    if not image_paths:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("No possession debug frames were selected.\n", encoding="utf-8", newline="\n")
        return
    cols = min(4, max(1, len(image_paths)))
    rows = int(np.ceil(len(image_paths) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.5, rows * 3.2))
    axes_arr = np.asarray(axes).reshape(-1)
    for ax, image_path in zip(axes_arr, image_paths):
        ax.imshow(plt.imread(image_path))
        ax.set_title(image_path.stem, fontsize=8)
        ax.axis("off")
    for ax in axes_arr[len(image_paths) :]:
        ax.axis("off")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _suspect_issue(debug_df: pd.DataFrame, ball: pd.DataFrame, players: pd.DataFrame, columns: dict[str, Any], threshold: float) -> str:
    if players.empty or columns["player_x_col"] not in players.columns or columns["player_y_col"] not in players.columns:
        return "player_coordinate_missing"
    if columns["coordinate_system_used"] == "pitch_m":
        detected = debug_df[debug_df["detected_flag"].astype(bool)]
        if not detected.empty:
            outlier = (
                (pd.to_numeric(detected["ball_x"], errors="coerce") < -5)
                | (pd.to_numeric(detected["ball_x"], errors="coerce") > PITCH_WIDTH_M + 5)
                | (pd.to_numeric(detected["ball_y"], errors="coerce") < -5)
                | (pd.to_numeric(detected["ball_y"], errors="coerce") > PITCH_HEIGHT_M + 5)
            )
            if float(outlier.mean()) > 0.1:
                return "ball_coordinate_outlier"
    else:
        if {"ball_x_m", "ball_y_m"}.issubset(ball.columns) and not ball[["ball_x_m", "ball_y_m"]].notna().all(axis=1).any():
            return "pitch_calibration_possible_error"
    stats = _distance_stats(debug_df["nearest_distance"])
    median = stats.get("nearest_player_distance_median")
    p90 = stats.get("nearest_player_distance_p90")
    if median is not None and median > threshold:
        return "ball_player_distance_too_large"
    if p90 is not None and p90 > threshold * 2:
        return "annotation_possible_error"
    return "ok"


def generate_possession_debug(
    ball_tracks_csv: str | Path,
    all_tracks_csv: str | Path,
    frames_dir: str | Path,
    contact_sheet_png: str | Path,
    histogram_png: str | Path,
    timeline_png: str | Path,
    report_json: str | Path,
    threshold_m: float = 12.0,
    max_frames: int = 24,
    mode: str = "representative",
) -> dict[str, Any]:
    debug_df, ball, players, columns = build_possession_debug_table(
        ball_tracks_csv=ball_tracks_csv,
        all_tracks_csv=all_tracks_csv,
        threshold_m=threshold_m,
    )
    threshold = float(columns["threshold"])
    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    selected = _choose_frames(debug_df, max_frames=max_frames, mode=mode)

    image_paths: list[Path] = []
    for _, frame_row in selected.iterrows():
        output_path = frames_dir / f"frame_{int(frame_row['frame_index']):06d}.png"
        _draw_debug_frame(frame_row, players, columns, threshold, output_path)
        image_paths.append(output_path)

    _save_contact_sheet(image_paths, contact_sheet_png)
    _save_histogram(debug_df, threshold, columns["unit"], histogram_png)
    _save_distance_timeline(debug_df, threshold, columns["unit"], timeline_png)

    unknown_reasons = (
        debug_df.loc[debug_df["possession_team"].eq("unknown"), "unknown_reason"].fillna("").value_counts().to_dict()
        if not debug_df.empty
        else {}
    )
    stats = _distance_stats(debug_df["nearest_distance"] if "nearest_distance" in debug_df.columns else pd.Series(dtype=float))
    suspected_issue = _suspect_issue(debug_df, ball, players, columns, threshold) if not debug_df.empty else "ok"
    selected_frames = [
        {
            "frame_index": int(row["frame_index"]),
            "time_sec": _safe_float(row.get("time_sec")),
            "nearest_distance": _safe_float(row.get("nearest_distance")),
            "possession_team": str(row.get("possession_team") or "unknown"),
            "unknown_reason": str(row.get("unknown_reason") or ""),
            "nearest_track_id": None if pd.isna(row.get("nearest_track_id")) else int(row.get("nearest_track_id")),
            "nearest_team_label": str(row.get("nearest_team_label") or "unknown"),
        }
        for _, row in selected.iterrows()
    ]
    report = {
        "threshold": threshold,
        "threshold_m": float(threshold_m),
        "mode": mode,
        "max_frames": int(max_frames),
        "coordinate_system_used": columns["coordinate_system_used"],
        "ball_columns_used": [columns["ball_x_col"], columns["ball_y_col"]],
        "player_columns_used": [columns["player_x_col"], columns["player_y_col"]],
        "distance_unit": columns["unit"],
        "distance_stats": stats,
        "unknown_reasons": {str(key): int(value) for key, value in unknown_reasons.items()},
        "selected_frames": selected_frames,
        "suspected_issue": suspected_issue,
        "outputs": {
            "frames_dir": str(frames_dir),
            "contact_sheet_png": str(contact_sheet_png),
            "histogram_png": str(histogram_png),
            "timeline_png": str(timeline_png),
        },
    }
    write_json(report_json, report)
    return report
