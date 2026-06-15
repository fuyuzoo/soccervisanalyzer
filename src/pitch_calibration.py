from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .utils import AppError, ensure_parent_dir, save_json
from .video_io import VideoReader


@dataclass
class PitchCalibration:
    image_points: list[list[float]]
    world_points: list[list[float]]
    homography_matrix: list[list[float]]
    pitch_width_m: float
    pitch_height_m: float
    calibration_frame_index: int


def default_corner_world_points(pitch_width_m: float, pitch_height_m: float) -> list[list[float]]:
    return [
        [0.0, 0.0],
        [pitch_width_m, 0.0],
        [pitch_width_m, pitch_height_m],
        [0.0, pitch_height_m],
    ]


def parse_world_points(text: str | None) -> list[list[float]] | None:
    if not text:
        return None
    points: list[list[float]] = []
    try:
        for item in text.split(";"):
            x_text, y_text = item.split(",")
            points.append([float(x_text.strip()), float(y_text.strip())])
    except ValueError as exc:
        raise AppError(
            "--world-points の形式が正しくありません。例: \"0,0;105,0;105,68;0,68\""
        ) from exc
    if len(points) < 4:
        raise AppError("ホモグラフィ計算にはworld pointが4点以上必要です。")
    return points


def load_frame_for_calibration(video_path: str | Path, frame_index: int):
    reader = VideoReader(video_path)
    try:
        reader.seek(frame_index)
        ok, frame = reader.read()
        if not ok:
            raise AppError(f"キャリブレーション用フレームを読み込めませんでした: {frame_index}")
        return frame
    finally:
        reader.release()


def collect_image_points(frame, point_count: int) -> list[list[float]]:
    points: list[tuple[int, int]] = []
    window_name = "Pitch calibration - click points"
    display = frame.copy()

    def redraw() -> None:
        nonlocal display
        display = frame.copy()
        for index, point in enumerate(points, start=1):
            cv2.circle(display, point, 10, (0, 0, 0), 3)
            cv2.circle(display, point, 6, (0, 255, 255), -1)
            cv2.putText(
                display,
                str(index),
                (point[0] + 9, point[1] - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.82,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                str(index),
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        help_lines = [
            f"Click {point_count} pitch reference points in order.",
            "Enter: confirm / Backspace: undo / Esc: cancel",
        ]
        for line_index, text in enumerate(help_lines):
            cv2.putText(
                display,
                text,
                (20, 34 + line_index * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (20, 220, 20),
                2,
                cv2.LINE_AA,
            )

    def on_mouse(event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < point_count:
            points.append((int(x), int(y)))
            redraw()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    redraw()

    while True:
        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10):  # Enter
            if len(points) == point_count:
                break
            print(f"まだ点が足りません: {len(points)}/{point_count}")
        elif key in (8, 127):  # Backspace/Delete
            if points:
                points.pop()
                redraw()
        elif key == 27:  # Esc
            cv2.destroyWindow(window_name)
            raise AppError("キャリブレーションをキャンセルしました。")

    cv2.destroyWindow(window_name)
    return [[float(x), float(y)] for x, y in points]


def compute_homography(image_points: list[list[float]], world_points: list[list[float]]) -> list[list[float]]:
    if len(image_points) != len(world_points):
        raise AppError("image_points と world_points の点数が一致していません。")
    if len(image_points) < 4:
        raise AppError("ホモグラフィ計算には4点以上の対応点が必要です。")

    image_np = np.asarray(image_points, dtype=np.float32)
    world_np = np.asarray(world_points, dtype=np.float32)
    h, mask = cv2.findHomography(image_np, world_np, method=cv2.RANSAC)
    if h is None or mask is None:
        raise AppError(
            "ホモグラフィ計算に失敗しました。\n"
            "クリック点の順序や、同一直線上に点が並んでいないかを確認してください。"
        )
    return h.astype(float).tolist()


def create_calibration(
    video_path: str | Path,
    output_path: str | Path,
    frame_index: int,
    pitch_width_m: float,
    pitch_height_m: float,
    world_points: list[list[float]] | None = None,
) -> PitchCalibration:
    if pitch_width_m <= 0 or pitch_height_m <= 0:
        raise AppError("pitch_width_m と pitch_height_m は正の数で指定してください。")

    resolved_world_points = world_points or default_corner_world_points(pitch_width_m, pitch_height_m)
    frame = load_frame_for_calibration(video_path, frame_index)
    image_points = collect_image_points(frame, len(resolved_world_points))
    homography = compute_homography(image_points, resolved_world_points)

    calibration = PitchCalibration(
        image_points=image_points,
        world_points=resolved_world_points,
        homography_matrix=homography,
        pitch_width_m=float(pitch_width_m),
        pitch_height_m=float(pitch_height_m),
        calibration_frame_index=int(frame_index),
    )
    ensure_parent_dir(output_path)
    save_json(output_path, calibration.__dict__)
    return calibration
