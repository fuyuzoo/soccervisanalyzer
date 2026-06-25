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


def save_acceleration_graph(df: pd.DataFrame, output_path: str | Path) -> None:
    ensure_parent_dir(output_path)
    plt.figure(figsize=(11, 4.8))
    time = pd.to_numeric(df.get("time_sec", pd.Series(range(len(df)))), errors="coerce")
    accel = pd.to_numeric(df.get("acceleration_m_s2", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    plt.plot(time, accel, color="#d29922", linewidth=1.4)
    plt.axhline(0.0, color="#8b949e", linewidth=1.0)
    plt.xlabel("time [sec]")
    plt.ylabel("acceleration [m/s2]")
    plt.title("Acceleration / Deceleration")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()


def save_activity_timeline(df: pd.DataFrame, output_path: str | Path) -> None:
    ensure_parent_dir(output_path)
    activities = df.get("movement_activity", df.get("activity", pd.Series("Idle", index=df.index))).fillna("Idle").astype(str)
    time = pd.to_numeric(df.get("time_sec", pd.Series(range(len(df)))), errors="coerce")
    labels = [
        "Idle",
        "Standing",
        "Walking",
        "Jogging",
        "Running",
        "Sprint",
        "Acceleration",
        "Deceleration",
        "Sharp Turn",
        "Back Pedal",
        "Side Step",
    ]
    mapping = {label: idx for idx, label in enumerate(labels)}
    values = activities.map(lambda item: mapping.get(item, len(labels))).astype(float)
    plt.figure(figsize=(12, 4.8))
    plt.scatter(time, values, c=values, cmap="tab20", s=10)
    plt.yticks(list(mapping.values()) + [len(labels)], labels + ["Other"])
    plt.xlabel("time [sec]")
    plt.title("Activity Timeline")
    plt.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()


def save_direction_map(df: pd.DataFrame, output_path: str | Path, pitch_width_m: float, pitch_height_m: float) -> None:
    ensure_parent_dir(output_path)
    valid = (
        df["pitch_x_m"].notna()
        & df["pitch_y_m"].notna()
        & df.get("heading_deg", pd.Series(np.nan, index=df.index)).notna()
        & (~df["lost_flag"].astype(bool))
    )
    plt.figure(figsize=(11, 7))
    _draw_pitch_base(pitch_width_m, pitch_height_m)
    if valid.any():
        sample = df.loc[valid].iloc[:: max(1, int(valid.sum() / 120))]
        heading = np.deg2rad(pd.to_numeric(sample["heading_deg"], errors="coerce").fillna(0.0))
        speed = pd.to_numeric(sample.get("speed_km_h", pd.Series(0.0, index=sample.index)), errors="coerce").fillna(0.0)
        u = np.cos(heading)
        v = np.sin(heading)
        plt.quiver(
            sample["pitch_x_m"],
            sample["pitch_y_m"],
            u,
            v,
            speed,
            cmap="plasma",
            angles="xy",
            scale_units="xy",
            scale=1.6,
            width=0.003,
        )
        plt.colorbar(label="speed [km/h]")
    plt.title("Direction Map")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_zone_transition_graph(zone_report: dict, output_path: str | Path) -> None:
    ensure_parent_dir(output_path)
    matrix = zone_report.get("transition_matrix", {})
    zones = list(zone_report.get("zones", []))
    values = np.zeros((len(zones), len(zones)), dtype=float)
    for i, src in enumerate(zones):
        for j, dst in enumerate(zones):
            values[i, j] = float(matrix.get(src, {}).get(dst, 0))
    plt.figure(figsize=(9, 8))
    if len(zones) > 0:
        plt.imshow(values, cmap="Blues")
        plt.xticks(range(len(zones)), zones, rotation=45, ha="right", fontsize=8)
        plt.yticks(range(len(zones)), zones, fontsize=8)
        for i in range(len(zones)):
            for j in range(len(zones)):
                if values[i, j] > 0:
                    plt.text(j, i, int(values[i, j]), ha="center", va="center", color="#111318", fontsize=8)
        plt.colorbar(label="transition count")
    plt.title("Zone Transition Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()


def save_movement_network(network: dict, output_path: str | Path) -> None:
    ensure_parent_dir(output_path)
    nodes = network.get("nodes", [])
    edges = network.get("edges", [])
    labels = [node.get("id") for node in nodes]
    angles = np.linspace(0, 2 * np.pi, max(1, len(labels)), endpoint=False)
    positions = {
        label: (np.cos(angle), np.sin(angle))
        for label, angle in zip(labels, angles)
    }
    plt.figure(figsize=(9, 9))
    ax = plt.gca()
    ax.set_aspect("equal")
    for edge in edges:
        src = edge.get("source")
        dst = edge.get("target")
        if src not in positions or dst not in positions:
            continue
        x1, y1 = positions[src]
        x2, y2 = positions[dst]
        weight = max(1.0, float(edge.get("weight", 1)))
        plt.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color="#58a6ff", lw=min(6.0, 0.8 + weight * 0.35), alpha=0.65),
        )
    dwell_values = {node.get("id"): float(node.get("dwell_time_sec", 0.0)) for node in nodes}
    max_dwell = max(dwell_values.values()) if dwell_values else 1.0
    for label in labels:
        x, y = positions[label]
        dwell = dwell_values.get(label, 0.0)
        size = 220 + 900 * (dwell / max(max_dwell, 1e-6))
        plt.scatter([x], [y], s=size, color="#2ea043", edgecolor="#f0f6fc", linewidth=1.2, zorder=3)
        plt.text(x, y, str(label).replace(" - ", "\n"), ha="center", va="center", fontsize=8, color="#f0f6fc", zorder=4)
    plt.axis("off")
    plt.title("Movement Network by Zone")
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
