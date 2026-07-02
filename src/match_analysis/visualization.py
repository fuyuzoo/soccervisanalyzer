from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


def _matplotlib_unavailable(path: str | Path) -> bool:
    if plt is not None:
        return False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("matplotlib is not installed; preview image was not generated.\n", encoding="utf-8")
    return True


def _save(path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close()


def save_ball_trajectory(ball_df: pd.DataFrame, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    plt.figure(figsize=(10, 6))
    valid = ball_df.get("detected_flag", pd.Series(False, index=ball_df.index)).astype(bool)
    if {"ball_x_m", "ball_y_m"}.issubset(ball_df.columns) and valid.any() and ball_df.loc[valid, "ball_x_m"].notna().any():
        plot_df = ball_df.loc[valid & ball_df["ball_x_m"].notna() & ball_df["ball_y_m"].notna()]
        x_col, y_col = "ball_x_m", "ball_y_m"
        xlabel, ylabel = "pitch x [m]", "pitch y [m]"
        title_suffix = "pitch coordinates"
        invert_y = False
    else:
        x_col = "ball_x_px" if "ball_x_px" in ball_df.columns else "ball_x"
        y_col = "ball_y_px" if "ball_y_px" in ball_df.columns else "ball_y"
        plot_df = ball_df.loc[valid & ball_df[x_col].notna() & ball_df[y_col].notna()] if x_col in ball_df.columns and y_col in ball_df.columns else pd.DataFrame()
        xlabel, ylabel = "image x [px]", "image y [px]"
        title_suffix = "image coordinates"
        invert_y = True
    if not plot_df.empty:
        plt.plot(plot_df[x_col], plot_df[y_col], color="#f59e0b", linewidth=1.8)
        plt.scatter(plot_df[x_col], plot_df[y_col], s=10, alpha=0.65)
        if invert_y:
            plt.gca().invert_yaxis()
    plt.title(f"Ball trajectory candidates ({title_suffix})")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.25)
    _save(path)


def save_possession_graph(df: pd.DataFrame, path: str | Path, threshold: float | None = None, coordinate_system: str | None = None) -> None:
    if _matplotlib_unavailable(path):
        return
    plt.figure(figsize=(11, 4))
    mapping = {"team_a": 2, "team_b": 1, "contested": 0, "unknown": -1}
    y = df.get("possession_team", pd.Series("unknown", index=df.index)).map(mapping).fillna(-1)
    x = pd.to_numeric(df.get("time_sec", pd.Series(range(len(df)))), errors="coerce")
    plt.step(x, y, where="post", color="#58a6ff")
    plt.yticks([-1, 0, 1, 2], ["unknown", "contested", "team_b", "team_a"])
    plt.xlabel("time [sec]")
    suffix = ""
    if threshold is not None:
        unit = "m" if coordinate_system == "pitch_m" else "px"
        suffix = f" threshold={threshold:g}{unit}"
    if coordinate_system:
        suffix += f" ({coordinate_system})"
    plt.title(f"Possession estimate{suffix}")
    plt.grid(True, axis="x", alpha=0.25)
    _save(path)


def save_pass_network(network: dict, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    nodes = network.get("nodes", [])
    edges = network.get("edges", [])
    labels = [str(node.get("id")) for node in nodes]
    angles = np.linspace(0, 2 * np.pi, max(1, len(labels)), endpoint=False)
    pos = {label: (np.cos(angle), np.sin(angle)) for label, angle in zip(labels, angles)}
    plt.figure(figsize=(8, 8))
    for edge in edges:
        src = str(edge.get("source"))
        dst = str(edge.get("target"))
        if src not in pos or dst not in pos:
            continue
        x1, y1 = pos[src]
        x2, y2 = pos[dst]
        weight = max(1, float(edge.get("weight", 1)))
        plt.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=min(5, weight), color="#2f81f7", alpha=0.7))
    for label in labels:
        x, y = pos[label]
        plt.scatter([x], [y], s=700, color="#238636", edgecolor="white")
        plt.text(x, y, label, ha="center", va="center", color="white", fontsize=9)
    plt.axis("off")
    plt.title("Pass network candidates")
    _save(path)


def save_formation_map(all_tracks: pd.DataFrame, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    plt.figure(figsize=(11, 7))
    for team, color in [("team_a", "#2f81f7"), ("team_b", "#f85149")]:
        team_df = all_tracks[all_tracks.get("effective_team_label", pd.Series("", index=all_tracks.index)).eq(team)]
        if {"pitch_x_m", "pitch_y_m"}.issubset(team_df.columns) and not team_df.empty:
            plt.scatter(team_df["pitch_x_m"], team_df["pitch_y_m"], s=8, alpha=0.25, color=color, label=team)
            centroids = team_df.groupby("track_id")[["pitch_x_m", "pitch_y_m"]].mean(numeric_only=True)
            plt.scatter(centroids["pitch_x_m"], centroids["pitch_y_m"], s=80, edgecolor="white", color=color)
    plt.xlabel("pitch x [m]")
    plt.ylabel("pitch y [m]")
    plt.title("Formation map")
    plt.legend()
    plt.grid(True, alpha=0.25)
    _save(path)


def save_team_shape_graph(shape_df: pd.DataFrame, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    plt.figure(figsize=(11, 4.5))
    for team, color in [("team_a", "#2f81f7"), ("team_b", "#f85149")]:
        df = shape_df[shape_df.get("team_label", pd.Series("", index=shape_df.index)).eq(team)]
        if not df.empty:
            plt.plot(df["time_sec"], df["compactness"], label=f"{team} compactness", color=color)
    plt.xlabel("time [sec]")
    plt.title("Team shape compactness")
    plt.legend()
    plt.grid(True, alpha=0.25)
    _save(path)


def save_pressing_graph(df: pd.DataFrame, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    plt.figure(figsize=(11, 4.5))
    x = pd.to_numeric(df.get("time_sec", pd.Series(range(len(df)))), errors="coerce")
    y = pd.to_numeric(df.get("pressing_intensity", pd.Series(0, index=df.index)), errors="coerce")
    plt.plot(x, y, color="#d29922")
    plt.xlabel("time [sec]")
    plt.ylabel("pressing intensity")
    plt.title("Pressing index")
    plt.grid(True, alpha=0.25)
    _save(path)


def save_offside_preview(df: pd.DataFrame, path: str | Path) -> None:
    if _matplotlib_unavailable(path):
        return
    plt.figure(figsize=(11, 4.5))
    x = pd.to_numeric(df.get("time_sec", pd.Series(range(len(df)))), errors="coerce")
    for team, color in [("team_a", "#2f81f7"), ("team_b", "#f85149")]:
        col = f"{team}_offside_line_x_m"
        if col in df.columns:
            plt.plot(x, df[col], label=team, color=color)
    plt.xlabel("time [sec]")
    plt.ylabel("line x [m]")
    plt.title("Offside line candidates")
    plt.legend()
    plt.grid(True, alpha=0.25)
    _save(path)
