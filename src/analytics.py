from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import AppError, ensure_parent_dir, load_json, transform_points_homography


REQUIRED_TRACK_COLUMNS = {
    "frame_index",
    "time_sec",
    "track_id",
    "foot_x",
    "foot_y",
    "lost_flag",
}


def _as_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def load_track_csv(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise AppError(f"追跡CSVが見つかりません: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise AppError(f"追跡CSVを読み込めませんでした: {csv_path}") from exc
    missing = REQUIRED_TRACK_COLUMNS - set(df.columns)
    if missing:
        raise AppError(f"追跡CSVに必要な列がありません: {', '.join(sorted(missing))}")
    if df.empty:
        raise AppError("追跡CSVが空です。run_tracker.py で追跡を実行してください。")
    return df


def load_pitch_config(path: str | Path) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise AppError(
            f"pitch_config.json が見つかりません: {config_path}\n"
            "先に calibrate_pitch.py を実行してください。"
        )
    config = load_json(config_path)
    if not config.get("homography_matrix"):
        raise AppError(
            "pitch_config.json に homography_matrix がありません。\n"
            "先に calibrate_pitch.py でキャリブレーションしてください。"
        )
    return config


def analyze_track(
    track_csv: str | Path,
    pitch_config_json: str | Path,
    output_csv: str | Path,
    smoothing_window: int = 5,
    max_speed_km_h: float = 40.0,
) -> tuple[pd.DataFrame, dict]:
    df = load_track_csv(track_csv).copy()
    config = load_pitch_config(pitch_config_json)
    df["lost_flag"] = _as_bool_series(df["lost_flag"])

    valid = (~df["lost_flag"]) & df["foot_x"].notna() & df["foot_y"].notna()
    df["pitch_x_m"] = np.nan
    df["pitch_y_m"] = np.nan
    if valid.any():
        points = df.loc[valid, ["foot_x", "foot_y"]].to_numpy(dtype=np.float32)
        transformed = transform_points_homography(points, config["homography_matrix"])
        df.loc[valid, "pitch_x_m"] = transformed[:, 0]
        df.loc[valid, "pitch_y_m"] = transformed[:, 1]

    window = max(1, int(smoothing_window))
    # 解析は手動修正済みCSVを再利用できるよう、元座標を残しつつ平滑化列を内部的に使う。
    df["_smooth_x_m"] = df["pitch_x_m"].rolling(window=window, min_periods=1, center=True).median()
    df["_smooth_y_m"] = df["pitch_y_m"].rolling(window=window, min_periods=1, center=True).median()

    time_sec = pd.to_numeric(df["time_sec"], errors="coerce")
    dt = time_sec.diff()
    if dt.dropna().empty or float(dt.dropna().median()) <= 0:
        frame_diff = pd.to_numeric(df["frame_index"], errors="coerce").diff()
        inferred_fps = 30.0
        dt = frame_diff / inferred_fps
    dt = dt.fillna(0.0)

    prev_valid = valid.shift(1, fill_value=False)
    dx = df["_smooth_x_m"].diff()
    dy = df["_smooth_y_m"].diff()
    distance = np.sqrt(dx * dx + dy * dy)
    distance = distance.where(valid & prev_valid & (dt > 0), 0.0)
    speed_m_s = (distance / dt.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    raw_speed_km_h = speed_m_s * 3.6
    outlier_flag = (raw_speed_km_h >= max_speed_km_h) & valid & prev_valid

    # 誤検出やID入れ替わり由来の極端なジャンプは、上限クリップではなく欠損扱いにして前後から補間する。
    speed_km_h = raw_speed_km_h.mask(outlier_flag)
    speed_km_h = speed_km_h.interpolate(method="linear", limit_direction="both").fillna(0.0)
    speed_km_h = speed_km_h.rolling(window=window, min_periods=1, center=True).median()
    speed_km_h = speed_km_h.mask(speed_km_h >= max_speed_km_h)
    speed_km_h = speed_km_h.interpolate(method="linear", limit_direction="both").fillna(0.0)
    speed_m_s = speed_km_h / 3.6
    distance = speed_m_s * dt
    distance = distance.where(valid & prev_valid & (dt > 0), 0.0).fillna(0.0)

    df["raw_speed_km_h"] = raw_speed_km_h.fillna(0.0)
    df["speed_outlier_flag"] = outlier_flag.fillna(False)
    df["distance_from_prev_m"] = distance
    df["total_distance_m"] = df["distance_from_prev_m"].cumsum()
    df["speed_m_s"] = speed_m_s.fillna(0.0)
    df["speed_km_h"] = speed_km_h.fillna(0.0)

    lost_frame_count = int(df["lost_flag"].sum())
    valid_frame_count = int((~df["lost_flag"]).sum())
    total_frames = int(len(df))
    median_dt = float(pd.to_numeric(df["time_sec"], errors="coerce").diff().dropna().median() or 0.0)
    if median_dt <= 0:
        median_dt = 1.0 / 30.0

    summary = {
        "total_distance_m": float(df["total_distance_m"].iloc[-1]),
        "max_speed_km_h": float(df["speed_km_h"].max()),
        "average_speed_km_h": float(df.loc[valid, "speed_km_h"].mean() if valid.any() else 0.0),
        "active_time_sec": float(valid_frame_count * median_dt),
        "lost_frame_count": lost_frame_count,
        "speed_outlier_count": int(df["speed_outlier_flag"].sum()),
        "tracking_success_rate": float(valid_frame_count / total_frames if total_frames else 0.0),
    }

    df = df.drop(columns=["_smooth_x_m", "_smooth_y_m"])
    ensure_parent_dir(output_csv)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return df, summary
