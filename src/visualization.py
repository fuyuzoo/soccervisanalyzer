from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .player_tracker import ScoredCandidate, TrackRecord
from .utils import ensure_parent_dir


def draw_tracking_overlay(
    frame,
    record: TrackRecord,
    trajectory_points: list[tuple[int, int]],
    frame_index: int,
) -> None:
    color = (0, 220, 255)
    warning_color = (30, 30, 255)

    for i in range(1, len(trajectory_points)):
        cv2.line(frame, trajectory_points[i - 1], trajectory_points[i], (80, 240, 80), 2, cv2.LINE_AA)

    cv2.putText(
        frame,
        f"Frame: {frame_index}",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if record.lost_flag:
        cv2.putText(
            frame,
            "TARGET LOST - edit CSV or restart from another frame",
            (20, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            warning_color,
            2,
            cv2.LINE_AA,
        )
        return

    x1 = int(record.bbox_x1 or 0)
    y1 = int(record.bbox_y1 or 0)
    x2 = int(record.bbox_x2 or 0)
    y2 = int(record.bbox_y2 or 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    cv2.circle(frame, (int(record.foot_x or 0), int(record.foot_y or 0)), 5, (0, 255, 0), -1)
    label = f"TARGET id={record.track_id}"
    if record.target_score is not None:
        label += f" score={record.target_score:.2f}"
    if record.event:
        label += f" {record.event}"
    cv2.putText(
        frame,
        label,
        (x1, max(24, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_candidate_debug_overlay(
    frame,
    candidates: list[ScoredCandidate],
    target_track_id: int | None,
    target_lost: bool = False,
) -> None:
    """debug/frames用に全候補の役割とtarget_scoreを描画する。"""
    if target_lost:
        cv2.putText(
            frame,
            "LOST",
            (20, 112),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (30, 30, 255),
            2,
            cv2.LINE_AA,
        )
    for candidate in candidates:
        det = candidate.detection
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        if candidate.sam_mask is not None and candidate.mask_available:
            overlay = frame.copy()
            overlay[candidate.sam_mask.astype(bool)] = (0, 180, 255)
            frame[:] = cv2.addWeighted(overlay, 0.28, frame, 0.72, 0)
        is_target = (
            det.track_id == target_track_id
            and not candidate.excluded_by_referee_filter
            and not candidate.excluded_by_team_filter
            and not candidate.excluded_by_gate
            and not target_lost
        )
        team_display = (candidate.masked_team_label or candidate.team_label or "unknown").upper()
        role_display = (candidate.masked_role_label or candidate.role_label or "unknown").upper()
        if team_display not in {"TEAM_A", "TEAM_B"}:
            team_display = "UNKNOWN"
        if role_display == "REFEREE":
            role_token = "REFEREE"
        elif role_display == "PLAYER":
            role_token = "PLAYER"
        else:
            role_token = "UNKNOWN"
        if candidate.role_label == "referee":
            color = (255, 80, 255)
            label = "REFEREE"
        elif is_target:
            color = (0, 220, 255)
            label = "TARGET"
        else:
            color = (210, 210, 210)
            label = "CANDIDATE"
        if candidate.excluded_by_referee_filter:
            label += " referee_excluded"
        if candidate.excluded_by_team_filter:
            label += " team_excluded"
        if candidate.excluded_by_gate:
            label += " gate_excluded"
        label += f" id={det.track_id} score={candidate.target_score:.2f}"
        label += f" {team_display} {role_token}"
        label += f" team={candidate.team_label} role={candidate.role_label}"
        label += " gate_pass" if candidate.gate_pass else " gate_fail"
        if candidate.mask_quality_score is not None:
            label += f" mask_quality={candidate.mask_quality_score:.2f}"
        if candidate.mask_person_ratio is not None:
            label += f" person_ratio={candidate.mask_person_ratio:.2f}"
        if candidate.sam_used:
            label += " SAM_USED"
            if candidate.masked_color_similarity is not None:
                label += f" mcolor={candidate.masked_color_similarity:.2f}"
            if candidate.mask_quality_score is not None:
                label += f" mq={candidate.mask_quality_score:.2f}"
            if candidate.mask_person_ratio is not None:
                label += f" mr={candidate.mask_person_ratio:.2f}"
            if candidate.masked_team_label:
                label += f" mteam={candidate.masked_team_label}"
            if candidate.masked_role_label:
                label += f" mrole={candidate.masked_role_label}"
        else:
            label += " SAM_NOT_USED"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )


def save_pixel_trajectory(track_df: pd.DataFrame, output_path: str | Path, frame_width: int, frame_height: int) -> None:
    ensure_parent_dir(output_path)
    valid = (~track_df["lost_flag"].astype(bool)) & track_df["foot_x"].notna() & track_df["foot_y"].notna()
    plt.figure(figsize=(10, 6))
    plt.xlim(0, frame_width)
    plt.ylim(frame_height, 0)
    plt.xlabel("image x [px]")
    plt.ylabel("image y [px]")
    plt.title("Target player trajectory in video coordinates")
    if valid.any():
        plt.plot(track_df.loc[valid, "foot_x"], track_df.loc[valid, "foot_y"], color="#22a06b", linewidth=2)
        plt.scatter(track_df.loc[valid, "foot_x"].iloc[0], track_df.loc[valid, "foot_y"].iloc[0], color="#1f77b4", label="start")
        plt.scatter(track_df.loc[valid, "foot_x"].iloc[-1], track_df.loc[valid, "foot_y"].iloc[-1], color="#d62728", label="end")
        plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_pitch_trajectory(df: pd.DataFrame, output_path: str | Path, pitch_width_m: float, pitch_height_m: float) -> None:
    ensure_parent_dir(output_path)
    valid = df["pitch_x_m"].notna() & df["pitch_y_m"].notna() & (~df["lost_flag"].astype(bool))
    plt.figure(figsize=(11, 7))
    _draw_pitch_base(pitch_width_m, pitch_height_m)
    if valid.any():
        plt.plot(df.loc[valid, "pitch_x_m"], df.loc[valid, "pitch_y_m"], color="#e4572e", linewidth=2.2)
        plt.scatter(df.loc[valid, "pitch_x_m"].iloc[0], df.loc[valid, "pitch_y_m"].iloc[0], color="#1f77b4", label="start", zorder=5)
        plt.scatter(df.loc[valid, "pitch_x_m"].iloc[-1], df.loc[valid, "pitch_y_m"].iloc[-1], color="#d62728", label="end", zorder=5)
        plt.legend(loc="upper right")
    plt.title("Pitch trajectory")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_heatmap(df: pd.DataFrame, output_path: str | Path, pitch_width_m: float, pitch_height_m: float) -> None:
    ensure_parent_dir(output_path)
    valid = df["pitch_x_m"].notna() & df["pitch_y_m"].notna() & (~df["lost_flag"].astype(bool))
    plt.figure(figsize=(11, 7))
    _draw_pitch_base(pitch_width_m, pitch_height_m)
    if valid.any():
        plt.hist2d(
            df.loc[valid, "pitch_x_m"],
            df.loc[valid, "pitch_y_m"],
            bins=[40, 28],
            range=[[0, pitch_width_m], [0, pitch_height_m]],
            cmap="inferno",
            alpha=0.78,
        )
        plt.colorbar(label="frame count")
    plt.title("Target player heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_occupancy_heatmap(df: pd.DataFrame, output_path: str | Path, pitch_width_m: float, pitch_height_m: float) -> None:
    ensure_parent_dir(output_path)
    valid = df["pitch_x_m"].notna() & df["pitch_y_m"].notna() & (~df["lost_flag"].astype(bool))
    plt.figure(figsize=(11, 7))
    _draw_pitch_base(pitch_width_m, pitch_height_m)
    if valid.any():
        plt.hist2d(
            df.loc[valid, "pitch_x_m"],
            df.loc[valid, "pitch_y_m"],
            bins=[42, 28],
            range=[[0, pitch_width_m], [0, pitch_height_m]],
            cmap="magma",
            alpha=0.82,
        )
        plt.colorbar(label="occupancy frames")
    plt.title("Occupancy Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_movement_heatmap(df: pd.DataFrame, output_path: str | Path, pitch_width_m: float, pitch_height_m: float) -> None:
    ensure_parent_dir(output_path)
    valid = df["pitch_x_m"].notna() & df["pitch_y_m"].notna() & (~df["lost_flag"].astype(bool))
    weights = pd.to_numeric(df.get("distance_from_prev_m", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    plt.figure(figsize=(11, 7))
    _draw_pitch_base(pitch_width_m, pitch_height_m)
    if valid.any():
        plt.hist2d(
            df.loc[valid, "pitch_x_m"],
            df.loc[valid, "pitch_y_m"],
            bins=[42, 28],
            range=[[0, pitch_width_m], [0, pitch_height_m]],
            weights=weights.loc[valid],
            cmap="viridis",
            alpha=0.82,
        )
        plt.colorbar(label="movement distance [m]")
    plt.title("Movement Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_speed_graph(df: pd.DataFrame, output_path: str | Path) -> None:
    ensure_parent_dir(output_path)
    plt.figure(figsize=(11, 4.8))
    plt.plot(df["time_sec"], df["speed_km_h"], color="#2a6fbb", linewidth=1.8)
    plt.xlabel("time [sec]")
    plt.ylabel("speed [km/h]")
    plt.title("Estimated speed")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()


def _draw_pitch_base(pitch_width_m: float, pitch_height_m: float) -> None:
    plt.xlim(0, pitch_width_m)
    plt.ylim(pitch_height_m, 0)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("pitch x [m]")
    plt.ylabel("pitch y [m]")
    plt.plot([0, pitch_width_m, pitch_width_m, 0, 0], [0, 0, pitch_height_m, pitch_height_m, 0], color="#2c7a4b", linewidth=2)
    plt.axvline(pitch_width_m / 2.0, color="#2c7a4b", linewidth=1.4)
    center = plt.Circle((pitch_width_m / 2.0, pitch_height_m / 2.0), 9.15, color="#2c7a4b", fill=False, linewidth=1.4)
    plt.gca().add_patch(center)
    plt.grid(True, alpha=0.18)
