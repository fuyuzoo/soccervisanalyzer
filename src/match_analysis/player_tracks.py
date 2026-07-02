from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import add_pitch_coordinates_from_homography, load_json_safe, read_csv_or_empty, write_csv, write_json

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


PITCH_WIDTH_M = 105.0
PITCH_HEIGHT_M = 68.0

STANDARD_COLUMNS = [
    "frame_index",
    "time_sec",
    "track_id",
    "detection_id",
    "team_label",
    "role_label",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "foot_x_px",
    "foot_y_px",
    "pitch_x_m",
    "pitch_y_m",
    "velocity_m_s",
    "speed_km_h",
    "acceleration_m_s2",
    "direction_deg",
    "lost_flag",
    "interpolated_flag",
    "confidence",
    "target_score",
    "source_run",
    "coordinate_system",
]


def _matplotlib_unavailable(path: str | Path) -> bool:
    if plt is not None:
        return False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("matplotlib is not installed; player track preview was not generated.\n", encoding="utf-8", newline="\n")
    return True


def _safe_numeric(series: pd.Series, default: float = np.nan) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default)


def _bool_column(df: pd.DataFrame, column: str, default: bool = False) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=bool)
    series = df[column]
    if series.dtype == bool:
        return series.fillna(default).astype(bool)
    return series.fillna(default).astype(str).str.lower().isin({"true", "1", "yes", "y"}).astype(bool)


def _label_column(df: pd.DataFrame, *columns: str) -> pd.Series:
    for column in columns:
        if column in df.columns:
            values = df[column].fillna("unknown").astype(str)
            values = values.where(values.ne("") & values.ne("nan"), "unknown")
            return values
    return pd.Series("unknown", index=df.index)


def _mode_or_unknown(values: pd.Series) -> str:
    values = values.dropna().astype(str)
    values = values[values.ne("") & values.ne("unknown") & values.ne("nan")]
    if values.empty:
        return "unknown"
    return str(values.value_counts().index[0])


def _read_target_track_ids(tracks_raw_csv: str | Path) -> set[int]:
    target = read_csv_or_empty(tracks_raw_csv)
    if target.empty or "track_id" not in target.columns:
        return set()
    if "lost_flag" in target.columns:
        target = target[~_bool_column(target, "lost_flag")]
    ids = pd.to_numeric(target["track_id"], errors="coerce").dropna().astype(int)
    return set(ids.tolist())


def _extract_detection_id(df: pd.DataFrame) -> pd.Series:
    if "detection_id" in df.columns:
        return df["detection_id"]
    return pd.Series(pd.NA, index=df.index)


def _prepare_base_dataframe(
    all_tracks: pd.DataFrame,
    pitch_config: dict[str, Any],
    tracks_raw_csv: str | Path,
    source_run: str | None,
) -> pd.DataFrame:
    df = all_tracks.copy()
    if df.empty:
        return pd.DataFrame(columns=STANDARD_COLUMNS + ["is_target_player"])

    out = pd.DataFrame(index=df.index)
    out["frame_index"] = _safe_numeric(df.get("frame_index", pd.Series(0, index=df.index)), 0).astype(int)
    out["time_sec"] = _safe_numeric(df.get("time_sec", pd.Series(np.nan, index=df.index)))
    if out["time_sec"].isna().all():
        out["time_sec"] = out["frame_index"] / 25.0
    out["track_id"] = _safe_numeric(df.get("track_id", pd.Series(-1, index=df.index)), -1).astype(int)
    out["detection_id"] = _extract_detection_id(df)
    out["team_label"] = _label_column(df, "masked_team_label", "team_label")
    out["role_label"] = _label_column(df, "masked_role_label", "role_label")

    for column in ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]:
        out[column] = _safe_numeric(df.get(column, pd.Series(np.nan, index=df.index)))
    foot_x = "foot_x" if "foot_x" in df.columns else "foot_x_px"
    foot_y = "foot_y" if "foot_y" in df.columns else "foot_y_px"
    out["foot_x_px"] = _safe_numeric(df.get(foot_x, pd.Series(np.nan, index=df.index)))
    out["foot_y_px"] = _safe_numeric(df.get(foot_y, pd.Series(np.nan, index=df.index)))

    if {"pitch_x_m", "pitch_y_m"}.issubset(df.columns) and df["pitch_x_m"].notna().any():
        out["pitch_x_m"] = _safe_numeric(df["pitch_x_m"])
        out["pitch_y_m"] = _safe_numeric(df["pitch_y_m"])
    elif pitch_config:
        converted = add_pitch_coordinates_from_homography(
            out.rename(columns={"foot_x_px": "foot_x", "foot_y_px": "foot_y"}),
            "foot_x",
            "foot_y",
            pitch_config,
            out_x="pitch_x_m",
            out_y="pitch_y_m",
        )
        out["pitch_x_m"] = converted["pitch_x_m"]
        out["pitch_y_m"] = converted["pitch_y_m"]
    else:
        out["pitch_x_m"] = np.nan
        out["pitch_y_m"] = np.nan

    out["lost_flag"] = _bool_column(df, "lost_flag", False)
    out["interpolated_flag"] = _bool_column(df, "interpolated_flag", False)
    out["confidence"] = _safe_numeric(df.get("confidence", pd.Series(np.nan, index=df.index)))
    out["target_score"] = _safe_numeric(df.get("target_score", pd.Series(np.nan, index=df.index)))
    out["source_run"] = source_run or "project_root"
    has_pitch = out[["pitch_x_m", "pitch_y_m"]].notna().all(axis=1)
    out["coordinate_system"] = np.where(has_pitch, "pitch_m", "image_px")
    target_ids = _read_target_track_ids(tracks_raw_csv)
    out["is_target_player"] = out["track_id"].isin(target_ids)
    return out


def _add_kinematics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["track_id", "frame_index"]).reset_index(drop=True).copy()
    out["velocity_m_s"] = np.nan
    out["speed_km_h"] = np.nan
    out["acceleration_m_s2"] = np.nan
    out["direction_deg"] = np.nan
    if out.empty:
        return out

    for _, index in out.groupby("track_id").groups.items():
        group = out.loc[index].sort_values("frame_index")
        dt = pd.to_numeric(group["time_sec"], errors="coerce").diff()
        dx = pd.to_numeric(group["pitch_x_m"], errors="coerce").diff()
        dy = pd.to_numeric(group["pitch_y_m"], errors="coerce").diff()
        distance = np.sqrt(dx * dx + dy * dy)
        valid_dt = dt.where(dt > 0)
        velocity = distance / valid_dt
        acceleration = velocity.diff() / valid_dt
        direction = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 360.0
        out.loc[group.index, "velocity_m_s"] = velocity.replace([np.inf, -np.inf], np.nan)
        out.loc[group.index, "speed_km_h"] = (velocity * 3.6).replace([np.inf, -np.inf], np.nan)
        out.loc[group.index, "acceleration_m_s2"] = acceleration.replace([np.inf, -np.inf], np.nan)
        out.loc[group.index, "direction_deg"] = direction.replace([np.inf, -np.inf], np.nan)
    return out


def _pitch_outside_rate(group: pd.DataFrame) -> float:
    if group.empty or not {"pitch_x_m", "pitch_y_m"}.issubset(group.columns):
        return 0.0
    valid = group[["pitch_x_m", "pitch_y_m"]].notna().all(axis=1)
    if not valid.any():
        return 0.0
    outside = (
        (group.loc[valid, "pitch_x_m"] < 0)
        | (group.loc[valid, "pitch_x_m"] > PITCH_WIDTH_M)
        | (group.loc[valid, "pitch_y_m"] < 0)
        | (group.loc[valid, "pitch_y_m"] > PITCH_HEIGHT_M)
    )
    return float(outside.mean())


def evaluate_track_quality(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if df.empty:
        quality = pd.DataFrame()
        return quality, {"track_count": 0, "quality_counts": {}}

    rows: list[dict[str, Any]] = []
    for track_id, group in df.groupby("track_id"):
        group = group.sort_values("frame_index")
        frames = pd.to_numeric(group["frame_index"], errors="coerce").dropna()
        duration_frames = int(group["frame_index"].nunique())
        expected_frames = int(frames.max() - frames.min() + 1) if not frames.empty else duration_frames
        missing_rate = float(max(0.0, 1.0 - duration_frames / max(1, expected_frames)))
        duration_sec = float(group["time_sec"].max() - group["time_sec"].min()) if "time_sec" in group.columns and len(group) else 0.0
        speed = pd.to_numeric(group.get("speed_km_h", pd.Series(dtype=float)), errors="coerce")
        confidence = pd.to_numeric(group.get("confidence", pd.Series(dtype=float)), errors="coerce")
        jumps = pd.to_numeric(group.get("velocity_m_s", pd.Series(dtype=float)), errors="coerce")
        dt = pd.to_numeric(group["time_sec"], errors="coerce").diff()
        jump_m = jumps * dt
        outside_rate = _pitch_outside_rate(group)
        avg_conf = float(confidence.mean()) if confidence.notna().any() else None
        max_speed = float(speed.max()) if speed.notna().any() else None
        max_jump = float(jump_m.max()) if jump_m.notna().any() else None

        reasons: list[str] = []
        quality_label = "good"
        if duration_frames < 5:
            reasons.append("short_track")
            quality_label = "bad"
        if max_speed is not None and max_speed > 45.0:
            reasons.append("speed_outlier")
            quality_label = "bad"
        if max_jump is not None and max_jump > 10.0:
            reasons.append("jump_outlier")
            quality_label = "bad"
        if outside_rate > 0.25:
            reasons.append("pitch_outside")
            quality_label = "bad"
        if avg_conf is not None and avg_conf < 0.25:
            reasons.append("low_confidence")
            quality_label = "bad"
        if quality_label != "bad":
            if duration_frames < 20 or missing_rate > 0.25 or (max_jump is not None and max_jump > 5.0) or outside_rate > 0.05:
                quality_label = "warning"

        rows.append(
            {
                "track_id": int(track_id),
                "duration_frames": duration_frames,
                "duration_sec": duration_sec,
                "missing_rate": missing_rate,
                "average_confidence": avg_conf,
                "average_speed_km_h": float(speed.mean()) if speed.notna().any() else None,
                "max_speed_km_h": max_speed,
                "average_jump_m": float(jump_m.mean()) if jump_m.notna().any() else None,
                "max_jump_m": max_jump,
                "pitch_bounds_outside_rate": outside_rate,
                "role_label": _mode_or_unknown(group["role_label"]) if "role_label" in group.columns else "unknown",
                "team_label": _mode_or_unknown(group["team_label"]) if "team_label" in group.columns else "unknown",
                "is_target_player": bool(group.get("is_target_player", pd.Series(False, index=group.index)).astype(bool).any()),
                "quality": quality_label,
                "quality_reasons": ",".join(reasons),
            }
        )

    quality = pd.DataFrame(rows).sort_values(["quality", "duration_frames"], ascending=[True, False]).reset_index(drop=True)
    counts = quality["quality"].value_counts().to_dict() if not quality.empty else {}
    report = {
        "track_count": int(len(quality)),
        "quality_counts": {str(key): int(value) for key, value in counts.items()},
        "bad_track_count": int(counts.get("bad", 0)),
        "warning_track_count": int(counts.get("warning", 0)),
        "good_track_count": int(counts.get("good", 0)),
        "bad_rate": float(counts.get("bad", 0) / max(1, len(quality))),
        "average_duration_frames": float(quality["duration_frames"].mean()) if not quality.empty else 0.0,
    }
    return quality, report


def save_all_players_trajectory(df: pd.DataFrame, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    fig, ax = plt.subplots(figsize=(11, 7))
    use_pitch = {"pitch_x_m", "pitch_y_m"}.issubset(df.columns) and df["pitch_x_m"].notna().any()
    x_col, y_col = ("pitch_x_m", "pitch_y_m") if use_pitch else ("foot_x_px", "foot_y_px")
    for track_id, group in df.groupby("track_id"):
        group = group.dropna(subset=[x_col, y_col])
        if len(group) < 2:
            continue
        ax.plot(group[x_col], group[y_col], linewidth=0.8, alpha=0.45)
    if use_pitch:
        ax.set_xlim(0, PITCH_WIDTH_M)
        ax.set_ylim(PITCH_HEIGHT_M, 0)
        ax.set_xlabel("pitch x [m]")
        ax.set_ylabel("pitch y [m]")
    else:
        ax.invert_yaxis()
        ax.set_xlabel("image x [px]")
        ax.set_ylabel("image y [px]")
    ax.set_title("All player trajectories")
    ax.grid(True, alpha=0.2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_team_trajectories(df: pd.DataFrame, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    fig, ax = plt.subplots(figsize=(11, 7))
    use_pitch = {"pitch_x_m", "pitch_y_m"}.issubset(df.columns) and df["pitch_x_m"].notna().any()
    x_col, y_col = ("pitch_x_m", "pitch_y_m") if use_pitch else ("foot_x_px", "foot_y_px")
    colors = {"team_a": "#2f81f7", "team_b": "#f85149", "unknown": "#8b949e", "referee": "#d29922"}
    for team, color in colors.items():
        team_df = df[df["team_label"].eq(team)]
        for _, group in team_df.groupby("track_id"):
            group = group.dropna(subset=[x_col, y_col])
            if len(group) >= 2:
                ax.plot(group[x_col], group[y_col], linewidth=0.8, alpha=0.35, color=color)
        valid = team_df.dropna(subset=[x_col, y_col])
        if not valid.empty:
            ax.scatter(valid[x_col], valid[y_col], s=4, alpha=0.18, color=color, label=team)
    if use_pitch:
        ax.set_xlim(0, PITCH_WIDTH_M)
        ax.set_ylim(PITCH_HEIGHT_M, 0)
    else:
        ax.invert_yaxis()
    ax.set_title("Team trajectories")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_player_presence_timeline(df: pd.DataFrame, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    tracks = sorted(df["track_id"].dropna().astype(int).unique().tolist())
    y_lookup = {track_id: i for i, track_id in enumerate(tracks)}
    for track_id, group in df.groupby("track_id"):
        y = y_lookup.get(int(track_id), 0)
        ax.scatter(group["frame_index"], [y] * len(group), s=5, alpha=0.55)
    ax.set_yticks(range(len(tracks)))
    ax.set_yticklabels([str(v) for v in tracks], fontsize=7)
    ax.set_xlabel("frame")
    ax.set_ylabel("track_id")
    ax.set_title("Player presence timeline")
    ax.grid(True, axis="x", alpha=0.2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_track_quality_plot(quality: pd.DataFrame, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    counts = quality["quality"].value_counts() if not quality.empty and "quality" in quality.columns else pd.Series(dtype=int)
    colors = {"good": "#238636", "warning": "#d29922", "bad": "#f85149"}
    axes[0].bar(counts.index.astype(str), counts.values, color=[colors.get(str(k), "#8b949e") for k in counts.index])
    axes[0].set_title("Track quality counts")
    if not quality.empty:
        axes[1].scatter(quality["duration_frames"], quality["max_speed_km_h"], c=[colors.get(str(v), "#8b949e") for v in quality["quality"]], alpha=0.8)
    axes[1].set_xlabel("duration frames")
    axes[1].set_ylabel("max speed [km/h]")
    axes[1].set_title("Duration vs max speed")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def standardize_player_tracks(
    all_tracks_csv: str | Path,
    tracks_raw_csv: str | Path,
    target_profile_json: str | Path,
    pitch_config_json: str | Path,
    output_csv: str | Path,
    report_json: str | Path,
    quality_csv: str | Path,
    quality_report_json: str | Path,
    quality_png: str | Path,
    all_players_trajectory_png: str | Path,
    team_trajectories_png: str | Path,
    player_presence_timeline_png: str | Path,
    source_run: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    all_tracks = read_csv_or_empty(all_tracks_csv)
    pitch_config = load_json_safe(pitch_config_json)
    target_profile = load_json_safe(target_profile_json)
    standardized = _prepare_base_dataframe(all_tracks, pitch_config, tracks_raw_csv, source_run)
    standardized = _add_kinematics(standardized)
    for column in STANDARD_COLUMNS:
        if column not in standardized.columns:
            standardized[column] = pd.NA
    output = standardized[STANDARD_COLUMNS + ["is_target_player"]].replace([np.inf, -np.inf], np.nan)
    quality, quality_report = evaluate_track_quality(output)

    coordinate_counts = output["coordinate_system"].value_counts().to_dict() if not output.empty else {}
    pitch_coverage = (
        float(output[["pitch_x_m", "pitch_y_m"]].notna().all(axis=1).mean()) if not output.empty else 0.0
    )
    team_unknown_rate = float(output["team_label"].eq("unknown").mean()) if not output.empty else 1.0
    report = {
        "row_count": int(len(output)),
        "track_count": int(output["track_id"].nunique()) if not output.empty else 0,
        "frame_count": int(output["frame_index"].nunique()) if not output.empty else 0,
        "source_all_tracks": str(all_tracks_csv),
        "source_run": source_run or "project_root",
        "pitch_config_used": bool(pitch_config),
        "target_profile_used": bool(target_profile),
        "coordinate_system_counts": {str(k): int(v) for k, v in coordinate_counts.items()},
        "pitch_coordinate_coverage": pitch_coverage,
        "team_unknown_rate": team_unknown_rate,
        "target_track_ids": sorted(_read_target_track_ids(tracks_raw_csv)),
        "track_quality": quality_report,
    }
    write_csv(output_csv, output)
    write_json(report_json, report)
    write_csv(quality_csv, quality)
    write_json(quality_report_json, quality_report)
    save_track_quality_plot(quality, quality_png)
    save_all_players_trajectory(output, all_players_trajectory_png)
    save_team_trajectories(output, team_trajectories_png)
    save_player_presence_timeline(output, player_presence_timeline_png)
    return output, quality, report


def count_id_switch_candidates(df: pd.DataFrame, max_jump_m: float = 8.0) -> int:
    if df.empty or "velocity_m_s" not in df.columns:
        return 0
    sorted_df = df.sort_values(["track_id", "frame_index"])
    count = 0
    for _, group in sorted_df.groupby("track_id"):
        dt = pd.to_numeric(group["time_sec"], errors="coerce").diff()
        jump = pd.to_numeric(group["velocity_m_s"], errors="coerce") * dt
        count += int((jump > max_jump_m).sum())
    return count
