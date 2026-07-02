from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def read_csv_or_empty(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def write_csv(path: str | Path, df: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.write(text)


def safe_float(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except Exception:
        return default


def bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    series = df[column]
    if series.dtype == bool:
        return series.fillna(False).astype(bool)
    return series.fillna(False).astype(str).str.lower().isin({"true", "1", "yes", "y"}).astype(bool)


def load_json_safe(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def transform_points_homography(points: np.ndarray, matrix: list[list[float]] | np.ndarray) -> np.ndarray:
    h = np.asarray(matrix, dtype=float)
    pts = np.asarray(points, dtype=float)
    ones = np.ones((pts.shape[0], 1), dtype=float)
    homogeneous = np.concatenate([pts[:, :2], ones], axis=1)
    transformed = homogeneous @ h.T
    denom = transformed[:, 2:3]
    denom[denom == 0] = np.nan
    return transformed[:, :2] / denom


def add_pitch_coordinates_from_homography(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    pitch_config: dict[str, Any],
    out_x: str = "pitch_x_m",
    out_y: str = "pitch_y_m",
) -> pd.DataFrame:
    out = df.copy()
    out[out_x] = np.nan
    out[out_y] = np.nan
    matrix = pitch_config.get("homography_matrix")
    if not matrix or x_col not in out.columns or y_col not in out.columns or out.empty:
        return out
    valid = out[x_col].notna() & out[y_col].notna()
    if valid.any():
        pts = out.loc[valid, [x_col, y_col]].to_numpy(dtype=float)
        transformed = transform_points_homography(pts, matrix)
        out.loc[valid, out_x] = transformed[:, 0]
        out.loc[valid, out_y] = transformed[:, 1]
    return out


def frame_time_index(all_tracks: pd.DataFrame, fallback_frames: int = 0, fps: float = 30.0) -> pd.DataFrame:
    if not all_tracks.empty and {"frame_index", "time_sec"}.issubset(all_tracks.columns):
        return all_tracks[["frame_index", "time_sec"]].drop_duplicates().sort_values("frame_index").reset_index(drop=True)
    frames = list(range(max(0, int(fallback_frames))))
    return pd.DataFrame({"frame_index": frames, "time_sec": [frame / float(fps or 30.0) for frame in frames]})


def normalize_team_label(value: Any) -> str:
    text = str(value or "unknown").lower()
    if text in {"team_a", "team_b", "referee"}:
        return text
    return "unknown"


def choose_team_label(row: pd.Series) -> str:
    masked = normalize_team_label(row.get("masked_team_label"))
    if masked in {"team_a", "team_b"}:
        return masked
    return normalize_team_label(row.get("team_label"))
