from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .utils import AppError, ensure_parent_dir, save_json
from .video_io import VideoReader


DEFAULT_PITCH_WIDTH_M = 105.0
DEFAULT_PITCH_HEIGHT_M = 68.0
PENALTY_AREA_DEPTH_M = 16.5
PENALTY_AREA_WIDTH_M = 40.32
GOAL_AREA_DEPTH_M = 5.5
GOAL_AREA_WIDTH_M = 18.32
GOAL_WIDTH_M = 7.32

DEFAULT_CORNER_POINT_LABELS = [
    "top_left_corner",
    "top_right_corner",
    "bottom_right_corner",
    "bottom_left_corner",
]
DEFAULT_RECOMMENDED_POINT_LABELS = [
    "top_left_corner",
    "top_right_corner",
    "bottom_right_corner",
    "bottom_left_corner",
    "center_spot",
    "halfway_top_touchline",
    "halfway_bottom_touchline",
    "left_penalty_area_top_right",
    "left_penalty_area_bottom_right",
    "right_penalty_area_top_left",
    "right_penalty_area_bottom_left",
]


@dataclass
class PitchCalibration:
    image_points: list[list[float]]
    world_points: list[list[float]]
    homography_matrix: list[list[float]]
    pitch_width_m: float
    pitch_height_m: float
    calibration_frame_index: int
    point_labels: list[str]
    reprojection_error_mean: float
    reprojection_error_max: float
    reprojection_errors: list[float]
    calibration_quality: str
    used_ransac: bool
    inlier_count: int
    outlier_count: int
    inlier_mask: list[bool]
    coordinate_direction: str
    pitch_orientation: str
    left_goal_label: str
    right_goal_label: str
    overlay_path: str | None = None
    warp_preview_path: str | None = None


def pitch_point_presets(pitch_width_m: float, pitch_height_m: float) -> dict[str, list[float]]:
    center_y = pitch_height_m / 2.0
    center_x = pitch_width_m / 2.0
    penalty_top = (pitch_height_m - PENALTY_AREA_WIDTH_M) / 2.0
    penalty_bottom = penalty_top + PENALTY_AREA_WIDTH_M
    goal_area_top = (pitch_height_m - GOAL_AREA_WIDTH_M) / 2.0
    goal_area_bottom = goal_area_top + GOAL_AREA_WIDTH_M
    goal_top = center_y - GOAL_WIDTH_M / 2.0
    goal_bottom = center_y + GOAL_WIDTH_M / 2.0
    left_penalty_x = PENALTY_AREA_DEPTH_M
    right_penalty_x = pitch_width_m - PENALTY_AREA_DEPTH_M
    left_goal_area_x = GOAL_AREA_DEPTH_M
    right_goal_area_x = pitch_width_m - GOAL_AREA_DEPTH_M
    return {
        "top_left_corner": [0.0, 0.0],
        "top_right_corner": [pitch_width_m, 0.0],
        "bottom_left_corner": [0.0, pitch_height_m],
        "bottom_right_corner": [pitch_width_m, pitch_height_m],
        "center_spot": [center_x, center_y],
        "halfway_top_touchline": [center_x, 0.0],
        "halfway_bottom_touchline": [center_x, pitch_height_m],
        "left_goal_center": [0.0, center_y],
        "right_goal_center": [pitch_width_m, center_y],
        "left_goal_left_post": [0.0, goal_top],
        "left_goal_right_post": [0.0, goal_bottom],
        "right_goal_left_post": [pitch_width_m, goal_top],
        "right_goal_right_post": [pitch_width_m, goal_bottom],
        "left_penalty_area_top_left": [0.0, penalty_top],
        "left_penalty_area_top_right": [left_penalty_x, penalty_top],
        "left_penalty_area_bottom_left": [0.0, penalty_bottom],
        "left_penalty_area_bottom_right": [left_penalty_x, penalty_bottom],
        "right_penalty_area_top_left": [right_penalty_x, penalty_top],
        "right_penalty_area_top_right": [pitch_width_m, penalty_top],
        "right_penalty_area_bottom_left": [right_penalty_x, penalty_bottom],
        "right_penalty_area_bottom_right": [pitch_width_m, penalty_bottom],
        "left_goal_area_top_left": [0.0, goal_area_top],
        "left_goal_area_top_right": [left_goal_area_x, goal_area_top],
        "left_goal_area_bottom_left": [0.0, goal_area_bottom],
        "left_goal_area_bottom_right": [left_goal_area_x, goal_area_bottom],
        "right_goal_area_top_left": [right_goal_area_x, goal_area_top],
        "right_goal_area_top_right": [pitch_width_m, goal_area_top],
        "right_goal_area_bottom_left": [right_goal_area_x, goal_area_bottom],
        "right_goal_area_bottom_right": [pitch_width_m, goal_area_bottom],
    }


PITCH_POINT_LABELS = list(pitch_point_presets(DEFAULT_PITCH_WIDTH_M, DEFAULT_PITCH_HEIGHT_M).keys())

PITCH_POINT_DESCRIPTIONS_JA = {
    "top_left_corner": "左上コーナー",
    "top_right_corner": "右上コーナー",
    "bottom_left_corner": "左下コーナー",
    "bottom_right_corner": "右下コーナー",
    "center_spot": "センタースポット",
    "halfway_top_touchline": "センターライン上側タッチライン交点",
    "halfway_bottom_touchline": "センターライン下側タッチライン交点",
    "left_goal_center": "左ゴール中央",
    "right_goal_center": "右ゴール中央",
    "left_goal_left_post": "左ゴール上側ポスト",
    "left_goal_right_post": "左ゴール下側ポスト",
    "right_goal_left_post": "右ゴール上側ポスト",
    "right_goal_right_post": "右ゴール下側ポスト",
    "left_penalty_area_top_left": "左ペナルティエリア上側ゴールライン角",
    "left_penalty_area_top_right": "左ペナルティエリア上側内角",
    "left_penalty_area_bottom_left": "左ペナルティエリア下側ゴールライン角",
    "left_penalty_area_bottom_right": "左ペナルティエリア下側内角",
    "right_penalty_area_top_left": "右ペナルティエリア上側内角",
    "right_penalty_area_top_right": "右ペナルティエリア上側ゴールライン角",
    "right_penalty_area_bottom_left": "右ペナルティエリア下側内角",
    "right_penalty_area_bottom_right": "右ペナルティエリア下側ゴールライン角",
    "left_goal_area_top_left": "左ゴールエリア上側ゴールライン角",
    "left_goal_area_top_right": "左ゴールエリア上側内角",
    "left_goal_area_bottom_left": "左ゴールエリア下側ゴールライン角",
    "left_goal_area_bottom_right": "左ゴールエリア下側内角",
    "right_goal_area_top_left": "右ゴールエリア上側内角",
    "right_goal_area_top_right": "右ゴールエリア上側ゴールライン角",
    "right_goal_area_bottom_left": "右ゴールエリア下側内角",
    "right_goal_area_bottom_right": "右ゴールエリア下側ゴールライン角",
}


def default_corner_world_points(pitch_width_m: float, pitch_height_m: float) -> list[list[float]]:
    presets = pitch_point_presets(pitch_width_m, pitch_height_m)
    return [presets[label] for label in DEFAULT_CORNER_POINT_LABELS]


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
            '--world-points の形式が正しくありません。例: "0,0;105,0;105,68;0,68"'
        ) from exc
    if len(points) < 4:
        raise AppError("ホモグラフィ計算にはworld pointが4点以上必要です。")
    return points


def parse_point_labels(text: str | None) -> list[str] | None:
    if not text:
        return None
    labels = [item.strip() for item in text.replace(";", ",").split(",") if item.strip()]
    if len(labels) < 4:
        raise AppError("--preset-points は4点以上指定してください。")
    return labels


def world_points_from_labels(
    labels: list[str],
    pitch_width_m: float,
    pitch_height_m: float,
) -> list[list[float]]:
    presets = pitch_point_presets(pitch_width_m, pitch_height_m)
    missing = [label for label in labels if label not in presets]
    if missing:
        raise AppError(
            "未対応の基準点ラベルがあります: "
            + ", ".join(missing)
            + "\n--list-points で利用可能なラベルを確認してください。"
        )
    return [presets[label] for label in labels]


def labels_for_world_points(world_points: list[list[float]], labels: list[str] | None) -> list[str]:
    if labels:
        return labels
    if len(world_points) == 4:
        return DEFAULT_CORNER_POINT_LABELS.copy()
    return [f"point_{index}" for index in range(1, len(world_points) + 1)]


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


def collect_image_points(frame, point_labels: list[str]) -> list[list[float]]:
    points: list[tuple[int, int]] = []
    window_name = "Pitch calibration - click labeled points"
    display = frame.copy()

    def redraw() -> None:
        nonlocal display
        display = frame.copy()
        for index, point in enumerate(points):
            label = point_labels[index]
            cv2.circle(display, point, 10, (0, 0, 0), 3)
            cv2.circle(display, point, 6, (0, 255, 255), -1)
            cv2.putText(
                display,
                f"{index + 1}:{label}",
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                f"{index + 1}:{label}",
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        next_label = point_labels[len(points)] if len(points) < len(point_labels) else "done"
        next_description = PITCH_POINT_DESCRIPTIONS_JA.get(next_label, next_label)
        cv2.rectangle(display, (12, 8), (760, 96), (0, 0, 0), -1)
        cv2.putText(
            display,
            f"NEXT {len(points) + 1}/{len(point_labels)}: {next_label}",
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            next_description,
            (24, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        help_lines = [
            "Enter: save / Backspace: undo / C: clear / Esc: cancel",
            "Use 8+ well-spread line intersections for better accuracy.",
        ]
        for line_index, text in enumerate(help_lines):
            cv2.putText(
                display,
                text,
                (20, 126 + line_index * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (20, 220, 20),
                2,
                cv2.LINE_AA,
            )

    def on_mouse(event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(point_labels):
            points.append((int(x), int(y)))
            redraw()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    redraw()

    while True:
        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10):
            if len(points) == len(point_labels):
                break
            print(f"まだ点が足りません: {len(points)}/{len(point_labels)}")
        elif key in (8, 127):
            if points:
                points.pop()
                redraw()
        elif key in (ord("c"), ord("C")):
            points.clear()
            redraw()
        elif key == 27:
            cv2.destroyWindow(window_name)
            raise AppError("キャリブレーションをキャンセルしました。")

    cv2.destroyWindow(window_name)
    return [[float(x), float(y)] for x, y in points]


def apply_homography(points_xy: np.ndarray, homography_matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(pts, homography_matrix)
    return transformed.reshape(-1, 2)


def quality_from_error(mean_error: float) -> str:
    if mean_error < 3.0:
        return "excellent"
    if mean_error < 8.0:
        return "good"
    if mean_error < 20.0:
        return "warning"
    return "bad"


def compute_homography(
    image_points: list[list[float]],
    world_points: list[list[float]],
    use_ransac: bool = True,
    ransac_threshold_px: float = 5.0,
) -> dict[str, Any]:
    if len(image_points) != len(world_points):
        raise AppError("image_points と world_points の点数が一致していません。")
    if len(image_points) < 4:
        raise AppError("ホモグラフィ計算には4点以上の対応点が必要です。")

    image_np = np.asarray(image_points, dtype=np.float32)
    world_np = np.asarray(world_points, dtype=np.float32)
    method = cv2.RANSAC if use_ransac and len(image_points) > 4 else 0
    world_to_image, mask = cv2.findHomography(world_np, image_np, method=method, ransacReprojThreshold=float(ransac_threshold_px))
    if world_to_image is None:
        raise AppError(
            "ホモグラフィ計算に失敗しました。\n"
            "クリック点の順序や、同一直線上に点が並んでいないかを確認してください。"
        )
    try:
        image_to_world = np.linalg.inv(world_to_image)
    except np.linalg.LinAlgError as exc:
        raise AppError(
            "ホモグラフィ行列が不安定です。点が一直線に近い、または同じ場所に集中していないか確認してください。"
        ) from exc
    projected_image = apply_homography(world_np, world_to_image)
    errors = np.linalg.norm(projected_image - image_np, axis=1)
    inlier_mask = mask.ravel().astype(bool).tolist() if mask is not None else [True] * len(image_points)
    inlier_count = int(sum(inlier_mask))
    outlier_count = int(len(inlier_mask) - inlier_count)
    inlier_errors = errors[np.asarray(inlier_mask, dtype=bool)] if inlier_count > 0 else errors
    mean_error = float(np.mean(inlier_errors)) if len(inlier_errors) else float("inf")
    max_error = float(np.max(errors)) if len(errors) else float("inf")
    return {
        "homography_matrix": image_to_world.astype(float).tolist(),
        "world_to_image_matrix": world_to_image.astype(float).tolist(),
        "projected_image_points": projected_image.astype(float).tolist(),
        "reprojection_errors": errors.astype(float).tolist(),
        "reprojection_error_mean": mean_error,
        "reprojection_error_max": max_error,
        "calibration_quality": quality_from_error(mean_error),
        "used_ransac": bool(method == cv2.RANSAC),
        "inlier_count": inlier_count,
        "outlier_count": outlier_count,
        "inlier_mask": inlier_mask,
    }


def draw_pitch_lines(image, scale: float, pitch_width_m: float, pitch_height_m: float) -> None:
    def pt(x: float, y: float) -> tuple[int, int]:
        return int(round(x * scale)), int(round(y * scale))

    color = (255, 255, 255)
    line = 2
    cv2.rectangle(image, pt(0, 0), pt(pitch_width_m, pitch_height_m), color, line)
    cv2.line(image, pt(pitch_width_m / 2, 0), pt(pitch_width_m / 2, pitch_height_m), color, line)
    cv2.circle(image, pt(pitch_width_m / 2, pitch_height_m / 2), int(round(9.15 * scale)), color, line)
    cv2.circle(image, pt(pitch_width_m / 2, pitch_height_m / 2), 4, (0, 255, 255), -1)
    penalty_top = (pitch_height_m - PENALTY_AREA_WIDTH_M) / 2.0
    penalty_bottom = penalty_top + PENALTY_AREA_WIDTH_M
    goal_area_top = (pitch_height_m - GOAL_AREA_WIDTH_M) / 2.0
    goal_area_bottom = goal_area_top + GOAL_AREA_WIDTH_M
    cv2.rectangle(image, pt(0, penalty_top), pt(PENALTY_AREA_DEPTH_M, penalty_bottom), color, line)
    cv2.rectangle(image, pt(pitch_width_m - PENALTY_AREA_DEPTH_M, penalty_top), pt(pitch_width_m, penalty_bottom), color, line)
    cv2.rectangle(image, pt(0, goal_area_top), pt(GOAL_AREA_DEPTH_M, goal_area_bottom), color, line)
    cv2.rectangle(image, pt(pitch_width_m - GOAL_AREA_DEPTH_M, goal_area_top), pt(pitch_width_m, goal_area_bottom), color, line)
    cv2.putText(image, "LEFT GOAL", pt(1.0, 3.0), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "RIGHT GOAL", pt(pitch_width_m - 20.0, 3.0), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)


def save_calibration_overlay(
    frame,
    image_points: list[list[float]],
    projected_image_points: list[list[float]],
    point_labels: list[str],
    errors: list[float],
    output_path: str | Path,
) -> None:
    ensure_parent_dir(output_path)
    image = frame.copy()
    for index, (point, projected) in enumerate(zip(image_points, projected_image_points)):
        x, y = int(round(point[0])), int(round(point[1]))
        px, py = int(round(projected[0])), int(round(projected[1]))
        label = point_labels[index] if index < len(point_labels) else f"point_{index + 1}"
        cv2.line(image, (x, y), (px, py), (0, 0, 255), 2)
        cv2.circle(image, (x, y), 7, (0, 255, 255), -1)
        cv2.circle(image, (px, py), 5, (255, 0, 255), -1)
        cv2.putText(
            image,
            f"{index + 1}:{label} {errors[index]:.1f}px",
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f"{index + 1}:{label} {errors[index]:.1f}px",
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(output_path), image)


def save_warp_preview(
    frame,
    homography_matrix: list[list[float]],
    pitch_width_m: float,
    pitch_height_m: float,
    output_path: str | Path,
    pixels_per_meter: float = 10.0,
) -> None:
    ensure_parent_dir(output_path)
    width_px = int(round(pitch_width_m * pixels_per_meter))
    height_px = int(round(pitch_height_m * pixels_per_meter))
    image_to_pitch = np.asarray(homography_matrix, dtype=np.float64)
    meter_to_pixel = np.asarray([[pixels_per_meter, 0, 0], [0, pixels_per_meter, 0], [0, 0, 1]], dtype=np.float64)
    warp_matrix = meter_to_pixel @ image_to_pitch
    warped = cv2.warpPerspective(frame, warp_matrix, (width_px, height_px))
    for x in np.arange(0, pitch_width_m + 0.1, 10.0):
        cv2.line(warped, (int(x * pixels_per_meter), 0), (int(x * pixels_per_meter), height_px), (80, 80, 80), 1)
    for y in np.arange(0, pitch_height_m + 0.1, 10.0):
        cv2.line(warped, (0, int(y * pixels_per_meter)), (width_px, int(y * pixels_per_meter)), (80, 80, 80), 1)
    draw_pitch_lines(warped, pixels_per_meter, pitch_width_m, pitch_height_m)
    cv2.imwrite(str(output_path), warped)


def create_calibration_from_points(
    video_path: str | Path,
    output_path: str | Path,
    frame_index: int,
    pitch_width_m: float,
    pitch_height_m: float,
    image_points: list[list[float]],
    world_points: list[list[float]] | None = None,
    point_labels: list[str] | None = None,
    use_ransac: bool = True,
    ransac_threshold_px: float = 5.0,
    coordinate_direction: str = "x_left_goal_to_right_goal_y_top_to_bottom",
    pitch_orientation: str = "left_goal_x0_right_goal_xmax",
    left_goal_label: str = "left_goal",
    right_goal_label: str = "right_goal",
    overlay_path: str | Path | None = None,
    warp_preview_path: str | Path | None = None,
) -> PitchCalibration:
    if pitch_width_m <= 0 or pitch_height_m <= 0:
        raise AppError("pitch_width_m と pitch_height_m は正の数で指定してください。")
    if len(image_points) < 4:
        raise AppError("キャリブレーションには最低4点が必要です。")

    if point_labels:
        resolved_world_points = world_points or world_points_from_labels(point_labels, pitch_width_m, pitch_height_m)
    else:
        resolved_world_points = world_points or default_corner_world_points(pitch_width_m, pitch_height_m)
    if point_labels:
        resolved_labels = labels_for_world_points(resolved_world_points, point_labels)
    elif world_points is None:
        resolved_labels = DEFAULT_CORNER_POINT_LABELS.copy()
    else:
        resolved_labels = [f"point_{index}" for index in range(1, len(resolved_world_points) + 1)]
    if len(image_points) != len(resolved_world_points):
        raise AppError("image_points と world_points の点数が一致していません。")
    if len(resolved_labels) != len(resolved_world_points):
        raise AppError("point_labels と world_points の点数が一致していません。")

    frame = load_frame_for_calibration(video_path, frame_index)
    result = compute_homography(image_points, resolved_world_points, use_ransac, ransac_threshold_px)

    overlay_text = str(overlay_path) if overlay_path else None
    warp_text = str(warp_preview_path) if warp_preview_path else None
    if overlay_path:
        save_calibration_overlay(
            frame,
            image_points,
            result["projected_image_points"],
            resolved_labels,
            result["reprojection_errors"],
            overlay_path,
        )
    if warp_preview_path:
        save_warp_preview(frame, result["homography_matrix"], pitch_width_m, pitch_height_m, warp_preview_path)

    calibration = PitchCalibration(
        image_points=image_points,
        world_points=resolved_world_points,
        homography_matrix=result["homography_matrix"],
        pitch_width_m=float(pitch_width_m),
        pitch_height_m=float(pitch_height_m),
        calibration_frame_index=int(frame_index),
        point_labels=resolved_labels,
        reprojection_error_mean=float(result["reprojection_error_mean"]),
        reprojection_error_max=float(result["reprojection_error_max"]),
        reprojection_errors=[float(value) for value in result["reprojection_errors"]],
        calibration_quality=str(result["calibration_quality"]),
        used_ransac=bool(result["used_ransac"]),
        inlier_count=int(result["inlier_count"]),
        outlier_count=int(result["outlier_count"]),
        inlier_mask=[bool(value) for value in result["inlier_mask"]],
        coordinate_direction=coordinate_direction,
        pitch_orientation=pitch_orientation,
        left_goal_label=left_goal_label,
        right_goal_label=right_goal_label,
        overlay_path=overlay_text,
        warp_preview_path=warp_text,
    )
    ensure_parent_dir(output_path)
    save_json(output_path, asdict(calibration))
    return calibration


def create_calibration(
    video_path: str | Path,
    output_path: str | Path,
    frame_index: int,
    pitch_width_m: float,
    pitch_height_m: float,
    world_points: list[list[float]] | None = None,
    point_labels: list[str] | None = None,
    use_ransac: bool = True,
    ransac_threshold_px: float = 5.0,
    coordinate_direction: str = "x_left_goal_to_right_goal_y_top_to_bottom",
    pitch_orientation: str = "left_goal_x0_right_goal_xmax",
    left_goal_label: str = "left_goal",
    right_goal_label: str = "right_goal",
    overlay_path: str | Path | None = None,
    warp_preview_path: str | Path | None = None,
) -> PitchCalibration:
    if pitch_width_m <= 0 or pitch_height_m <= 0:
        raise AppError("pitch_width_m と pitch_height_m は正の数で指定してください。")

    if point_labels:
        resolved_world_points = world_points or world_points_from_labels(point_labels, pitch_width_m, pitch_height_m)
    else:
        resolved_world_points = world_points or default_corner_world_points(pitch_width_m, pitch_height_m)
    if point_labels:
        resolved_labels = labels_for_world_points(resolved_world_points, point_labels)
    elif world_points is None:
        resolved_labels = DEFAULT_CORNER_POINT_LABELS.copy()
    else:
        resolved_labels = [f"point_{index}" for index in range(1, len(resolved_world_points) + 1)]
    if len(resolved_labels) != len(resolved_world_points):
        raise AppError("point_labels と world_points の点数が一致していません。")

    frame = load_frame_for_calibration(video_path, frame_index)
    image_points = collect_image_points(frame, resolved_labels)
    result = compute_homography(image_points, resolved_world_points, use_ransac, ransac_threshold_px)

    overlay_text = str(overlay_path) if overlay_path else None
    warp_text = str(warp_preview_path) if warp_preview_path else None
    if overlay_path:
        save_calibration_overlay(
            frame,
            image_points,
            result["projected_image_points"],
            resolved_labels,
            result["reprojection_errors"],
            overlay_path,
        )
    if warp_preview_path:
        save_warp_preview(frame, result["homography_matrix"], pitch_width_m, pitch_height_m, warp_preview_path)

    calibration = PitchCalibration(
        image_points=image_points,
        world_points=resolved_world_points,
        homography_matrix=result["homography_matrix"],
        pitch_width_m=float(pitch_width_m),
        pitch_height_m=float(pitch_height_m),
        calibration_frame_index=int(frame_index),
        point_labels=resolved_labels,
        reprojection_error_mean=float(result["reprojection_error_mean"]),
        reprojection_error_max=float(result["reprojection_error_max"]),
        reprojection_errors=[float(value) for value in result["reprojection_errors"]],
        calibration_quality=str(result["calibration_quality"]),
        used_ransac=bool(result["used_ransac"]),
        inlier_count=int(result["inlier_count"]),
        outlier_count=int(result["outlier_count"]),
        inlier_mask=[bool(value) for value in result["inlier_mask"]],
        coordinate_direction=coordinate_direction,
        pitch_orientation=pitch_orientation,
        left_goal_label=left_goal_label,
        right_goal_label=right_goal_label,
        overlay_path=overlay_text,
        warp_preview_path=warp_text,
    )
    ensure_parent_dir(output_path)
    save_json(output_path, asdict(calibration))
    return calibration
