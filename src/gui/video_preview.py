from __future__ import annotations

from pathlib import Path

import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout


class VideoPreviewWidget(QGroupBox):
    frame_changed = Signal(int)
    start_frame_requested = Signal(int)
    calibration_frame_requested = Signal(int)

    def __init__(self) -> None:
        super().__init__("動画プレビュー")
        self.video_path: Path | None = None
        self.capture: cv2.VideoCapture | None = None
        self.fps = 0.0
        self.total_frames = 0
        self.current_frame_index = 0
        self.current_pixmap: QPixmap | None = None

        self.image_label = QLabel("動画未選択/未検出")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(420, 240)
        self.image_label.setObjectName("videoPreview")

        self.info_label = QLabel("frame: - / time: -")
        self.path_label = QLabel("-")
        self.path_label.setWordWrap(True)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self.seek)

        self.set_start_button = QPushButton("このフレームをstart-frameに設定")
        self.set_calibration_button = QPushButton("現在フレームをcalibration frameに設定")
        self.set_start_button.clicked.connect(lambda: self.start_frame_requested.emit(self.current_frame_index))
        self.set_calibration_button.clicked.connect(lambda: self.calibration_frame_requested.emit(self.current_frame_index))

        button_row = QHBoxLayout()
        button_row.addWidget(self.set_start_button)
        button_row.addWidget(self.set_calibration_button)
        button_row.addStretch(1)

        layout = QVBoxLayout(self)
        layout.addWidget(self.image_label, 1)
        layout.addWidget(self.slider)
        layout.addWidget(self.info_label)
        layout.addWidget(self.path_label)
        layout.addLayout(button_row)
        self._set_controls_enabled(False)

    def load_video(self, path: str | Path | None) -> None:
        self.close_video()
        self.video_path = Path(path) if path else None
        if self.video_path is None:
            self._show_message("動画未選択/未検出")
            return
        self.path_label.setText(str(self.video_path))
        if not self.video_path.exists():
            self._show_message("動画未選択/未検出")
            return

        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            capture.release()
            self._show_message("動画を読み込めません")
            return

        self.capture = capture
        self.fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self.total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        max_frame = max(0, self.total_frames - 1)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max_frame)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._set_controls_enabled(True)
        self.seek(0)

    def close_video(self) -> None:
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.fps = 0.0
        self.total_frames = 0
        self.current_frame_index = 0
        self.current_pixmap = None
        self.slider.blockSignals(True)
        self.slider.setRange(0, 0)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._set_controls_enabled(False)

    def seek(self, frame_index: int) -> None:
        if self.capture is None:
            self._show_message("動画未選択/未検出")
            return
        frame_index = max(0, min(int(frame_index), max(0, self.total_frames - 1)))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self.capture.read()
        if not ok or frame is None:
            self._show_message("フレームを読み込めません")
            return

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        bytes_per_line = channels * width
        image = QImage(rgb.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).copy()
        self.current_pixmap = QPixmap.fromImage(image)
        self.current_frame_index = frame_index
        self.slider.blockSignals(True)
        self.slider.setValue(frame_index)
        self.slider.blockSignals(False)
        self._update_pixmap()
        self._update_info()
        self.frame_changed.emit(frame_index)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self) -> None:
        if self.current_pixmap is None or self.current_pixmap.isNull():
            return
        scaled = self.current_pixmap.scaled(
            self.image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setText("")
        self.image_label.setPixmap(scaled)

    def _update_info(self) -> None:
        time_sec = self.current_frame_index / self.fps if self.fps > 0 else 0.0
        last_frame = max(0, self.total_frames - 1)
        self.info_label.setText(
            f"frame: {self.current_frame_index} / {last_frame}    time: {time_sec:.3f} sec    fps: {self.fps:.3f}"
        )

    def _show_message(self, message: str) -> None:
        self.current_pixmap = None
        self.image_label.setPixmap(QPixmap())
        self.image_label.setText(message)
        self.info_label.setText("frame: - / time: -")
        if self.video_path is None:
            self.path_label.setText("-")
        self._set_controls_enabled(False)

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.slider.setEnabled(enabled)
        self.set_start_button.setEnabled(enabled)
        self.set_calibration_button.setEnabled(enabled)
