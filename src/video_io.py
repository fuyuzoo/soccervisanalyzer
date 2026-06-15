from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from .utils import AppError, ensure_parent_dir, require_file


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    width: int
    height: int
    frame_count: int


class VideoReader:
    def __init__(self, path: str | Path) -> None:
        video_path = require_file(path, "動画ファイル")
        self.path = video_path
        self.capture = cv2.VideoCapture(str(video_path))
        if not self.capture.isOpened():
            raise AppError(
                f"動画を読み込めませんでした: {video_path}\n"
                "mp4ファイルか、コーデックがWindows/OpenCVで読める形式か確認してください。"
            )

        fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or width <= 0 or height <= 0:
            self.release()
            raise AppError("動画のfpsまたは解像度を取得できませんでした。別のmp4で試してください。")
        self.info = VideoInfo(video_path, fps, width, height, frame_count)

    def seek(self, frame_index: int) -> None:
        if frame_index < 0:
            raise AppError("開始フレームは0以上を指定してください。")
        if self.info.frame_count > 0 and frame_index >= self.info.frame_count:
            raise AppError(
                f"開始フレームが動画の総フレーム数を超えています: {frame_index} >= {self.info.frame_count}"
            )
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    def read(self) -> tuple[bool, object]:
        return self.capture.read()

    def current_frame_index(self) -> int:
        return int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()


class VideoWriter:
    def __init__(self, path: str | Path, fps: float, width: int, height: int) -> None:
        ensure_parent_dir(path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if not self.writer.isOpened():
            raise AppError(
                f"出力動画を作成できませんでした: {path}\n"
                "出力先フォルダに書き込み権限があるか確認してください。"
            )

    def write(self, frame) -> None:
        self.writer.write(frame)

    def release(self) -> None:
        if self.writer is not None:
            self.writer.release()
