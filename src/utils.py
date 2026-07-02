from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None


class AppError(Exception):
    """ユーザーにそのまま表示できるアプリ用エラー。"""


def configure_utf8_stdio() -> None:
    """WindowsでもCLI/GUIログをUTF-8として扱いやすくする。"""
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def ensure_parent_dir(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def require_file(path: str | Path, label: str) -> Path:
    file_path = Path(path)
    if not file_path.exists():
        raise AppError(f"{label}が見つかりません: {file_path}")
    if not file_path.is_file():
        raise AppError(f"{label}として読み込めません。ファイルを指定してください: {file_path}")
    return file_path


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    ensure_parent_dir(path)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> dict[str, Any]:
    require_file(path, "JSONファイル")
    try:
        with Path(path).open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise AppError(f"JSONの形式が正しくありません: {path}") from exc


def bbox_iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def roi_to_xyxy(roi: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    x, y, w, h = roi
    return float(x), float(y), float(x + w), float(y + h)


def bbox_center(bbox: Iterable[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = map(float, bbox)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def bbox_foot(bbox: Iterable[float]) -> tuple[float, float]:
    x1, _y1, x2, y2 = map(float, bbox)
    return (x1 + x2) / 2.0, y2


def point_distance(a: tuple[float, float] | None, b: tuple[float, float] | None) -> float:
    if a is None or b is None:
        return float("inf")
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def transform_points_homography(
    points_xy: np.ndarray,
    homography_matrix: list[list[float]] | np.ndarray,
) -> np.ndarray:
    if points_xy.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    h = np.asarray(homography_matrix, dtype=np.float64)
    if h.shape != (3, 3):
        raise AppError("homography_matrix の形が不正です。calibrate_pitch.py を再実行してください。")
    if cv2 is None:
        pts_flat = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        ones = np.ones((pts_flat.shape[0], 1), dtype=np.float64)
        homogeneous = np.concatenate([pts_flat, ones], axis=1)
        transformed = homogeneous @ h.T
        denom = transformed[:, 2:3]
        denom[denom == 0] = np.nan
        return (transformed[:, :2] / denom).astype(np.float32)
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(pts, h)
    return transformed.reshape(-1, 2)


def print_error(message: str) -> None:
    print(f"\nエラー: {message}\n")


def print_info(message: str) -> None:
    print(f"[INFO] {message}")
