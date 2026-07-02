from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QComboBox,
    QPushButton,
    QPlainTextEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid as is_qt_object_valid

from src.pitch_calibration import (
    DEFAULT_PITCH_HEIGHT_M,
    DEFAULT_PITCH_WIDTH_M,
    GOAL_AREA_DEPTH_M,
    GOAL_AREA_WIDTH_M,
    PENALTY_AREA_DEPTH_M,
    PENALTY_AREA_WIDTH_M,
    pitch_point_presets,
)


class FilePicker(QWidget):
    path_changed = Signal(str)

    def __init__(self, title: str, file_filter: str = "All files (*.*)", mode: str = "file") -> None:
        super().__init__()
        self.title = title
        self.file_filter = file_filter
        self.mode = mode
        self.line_edit = QLineEdit()
        self.line_edit.setPlaceholderText("ファイルを選択")
        self.button = QPushButton("参照")
        self.button.clicked.connect(self._browse)
        self.line_edit.textChanged.connect(self.path_changed.emit)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.line_edit, 1)
        layout.addWidget(self.button)

    def path(self) -> str:
        return self.line_edit.text().strip()

    def set_path(self, path: str | Path) -> None:
        self.line_edit.setText(str(path))

    def _browse(self) -> None:
        if self.mode == "directory":
            selected = QFileDialog.getExistingDirectory(self, self.title)
        else:
            selected, _ = QFileDialog.getOpenFileName(self, self.title, "", self.file_filter)
        if selected:
            self.set_path(selected)


class StatusLabel(QLabel):
    def __init__(self, text: str = "未確認") -> None:
        super().__init__(text)
        self.setObjectName("statusLabel")
        self.set_status(None)

    def set_status(self, ok: bool | None, text: str | None = None) -> None:
        if ok is True:
            self.setText(text or "あり")
            self.setProperty("state", "ok")
        elif ok is False:
            self.setText(text or "なし")
            self.setProperty("state", "bad")
        else:
            self.setText(text or "未確認")
            self.setProperty("state", "neutral")
        self.style().unpolish(self)
        self.style().polish(self)


class StatusBadge(StatusLabel):
    def __init__(self, text: str = "未確認") -> None:
        super().__init__(text)
        self.setObjectName("statusBadge")

    def set_state(self, state: str, text: str | None = None) -> None:
        state = (state or "unknown").lower()
        if state == "error":
            css_state = "bad"
            default = "ERROR"
        elif state == "warning":
            css_state = "neutral"
            default = "WARNING"
        elif state == "ok":
            css_state = "ok"
            default = "OK"
        else:
            css_state = "neutral"
            default = "UNKNOWN"
        self.setText(text or default)
        self.setProperty("state", css_state)
        self.style().unpolish(self)
        self.style().polish(self)


class SectionHeader(QWidget):
    def __init__(self, title: str, eyebrow: str = "") -> None:
        super().__init__()
        self.eyebrow_label = QLabel(eyebrow)
        self.eyebrow_label.setObjectName("sectionEyebrow")
        self.title_label = QLabel(title)
        self.title_label.setObjectName("sectionTitle")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.setSpacing(2)
        if eyebrow:
            layout.addWidget(self.eyebrow_label)
        layout.addWidget(self.title_label)


class CardWidget(QFrame):
    def __init__(self, title: str = "") -> None:
        super().__init__()
        self.setObjectName("cardWidget")
        self.body_layout = QVBoxLayout(self)
        self.body_layout.setContentsMargins(12, 12, 12, 12)
        self.body_layout.setSpacing(10)
        if title:
            self.body_layout.addWidget(SectionHeader(title))

    def addWidget(self, widget: QWidget, stretch: int = 0) -> None:
        self.body_layout.addWidget(widget, stretch)

    def addLayout(self, layout) -> None:
        self.body_layout.addLayout(layout)


class MetricCard(QFrame):
    def __init__(self, title: str, unit: str = "", subtitle: str = "") -> None:
        super().__init__()
        self.unit = unit
        self.setObjectName("metricCard")
        self.title_label = QLabel(title)
        self.title_label.setObjectName("metricTitle")
        self.value_label = QLabel("未生成")
        self.value_label.setObjectName("metricValue")
        self.value_label.setWordWrap(True)
        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("metricSubtitle")
        self.subtitle_label.setWordWrap(True)
        self.status_badge = StatusBadge("")
        self.status_badge.hide()

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.title_label, 1)
        header.addWidget(self.status_badge)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)
        layout.addLayout(header)
        layout.addWidget(self.value_label)
        layout.addWidget(self.subtitle_label)

    def set_value(self, value: Any, status: str | None = None, subtitle: str | None = None) -> None:
        if not self._is_alive():
            return
        if value is None or value == "":
            text = "未生成"
        elif isinstance(value, float):
            text = f"{value:.2f}"
        else:
            text = str(value)
        if self.unit and text != "未生成":
            text = f"{text} {self.unit}"
        try:
            self.value_label.setText(text)
            if subtitle is not None:
                self.subtitle_label.setText(subtitle)
            if status:
                self.status_badge.set_state(status)
                self.status_badge.show()
            else:
                self.status_badge.hide()
        except RuntimeError:
            return

    def _is_alive(self) -> bool:
        try:
            return (
                is_qt_object_valid(self)
                and is_qt_object_valid(self.value_label)
                and is_qt_object_valid(self.subtitle_label)
                and is_qt_object_valid(self.status_badge)
            )
        except RuntimeError:
            return False


class ImageGrid(QGroupBox):
    def __init__(self, title: str, columns: int = 2) -> None:
        super().__init__(title)
        self.columns = max(1, columns)
        self.previews: dict[str, ImagePreviewWidget] = {}
        self.grid = QGridLayout(self)
        self.grid.setSpacing(10)

    def set_images(self, images: list[tuple[str, str]]) -> dict[str, ImagePreviewWidget]:
        self.previews.clear()
        for index, (key, title) in enumerate(images):
            preview = ImagePreviewWidget(title)
            self.previews[key] = preview
            self.grid.addWidget(preview, index // self.columns, index % self.columns)
        return self.previews


class RunSelectorBar(QWidget):
    def __init__(self, label: str = "Run") -> None:
        super().__init__()
        self.reload_button = QPushButton("再読み込み")
        self.run_combo = QComboBox()
        self.project_button = QPushButton("project")
        self.outputs_button = QPushButton("outputs")
        self.cache_button = QPushButton("cache")
        self.clips_button = QPushButton("clips")
        self.run_button = QPushButton("run")
        self.video_button = QPushButton("video")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.reload_button)
        layout.addWidget(QLabel(label))
        layout.addWidget(self.run_combo, 1)
        layout.addWidget(self.project_button)
        layout.addWidget(self.outputs_button)
        layout.addWidget(self.cache_button)
        layout.addWidget(self.clips_button)
        layout.addWidget(self.run_button)
        layout.addWidget(self.video_button)


class KeyValuePanel(QGroupBox):
    def __init__(self, title: str, keys: list[tuple[str, str]]) -> None:
        super().__init__(title)
        self.labels: dict[str, QLabel] = {}
        layout = QFormLayout(self)
        for key, caption in keys:
            value = QLabel("-")
            value.setTextInteractionFlags(value.textInteractionFlags())
            value.setWordWrap(True)
            value.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            layout.addRow(caption, value)
            self.labels[key] = value

    def set_values(self, values: dict[str, Any]) -> None:
        for key, label in self.labels.items():
            value = values.get(key)
            if value is None or value == "":
                label.setText("-")
            elif isinstance(value, float):
                label.setText(f"{value:.3f}")
            else:
                label.setText(str(value))


class ReadOnlyTextBox(QPlainTextEdit):
    def __init__(self, placeholder: str = "") -> None:
        super().__init__()
        self.setReadOnly(True)
        self.setPlaceholderText(placeholder)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)


class SummaryCard(QFrame):
    def __init__(self, title: str, unit: str = "") -> None:
        super().__init__()
        self.unit = unit
        self.setObjectName("summaryCard")
        self.title_label = QLabel(title)
        self.title_label.setObjectName("summaryCardTitle")
        self.value_label = QLabel("未生成")
        self.value_label.setObjectName("summaryCardValue")
        self.value_label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def set_value(self, value: Any) -> None:
        if value is None or value == "":
            self.value_label.setText("未生成")
            return
        if isinstance(value, float):
            text = f"{value:.2f}"
        else:
            text = str(value)
        if self.unit:
            text = f"{text} {self.unit}"
        self.value_label.setText(text)


class ImagePreviewWidget(QGroupBox):
    def __init__(self, title: str) -> None:
        super().__init__(title)
        self.image_path: Path | None = None
        self.pixmap: QPixmap | None = None
        self.image_label = QLabel("未生成")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(260, 170)
        self.image_label.setObjectName("imagePreview")
        self.path_label = QLabel("-")
        self.path_label.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addWidget(self.image_label, 1)
        layout.addWidget(self.path_label)

    def set_image(self, path: str | Path | None) -> None:
        self.image_path = Path(path) if path else None
        self.pixmap = None
        if self.image_path is None:
            self.image_label.setText("未生成")
            self.image_label.setPixmap(QPixmap())
            self.path_label.setText("-")
            return
        self.path_label.setText(str(self.image_path))
        if not self.image_path.exists():
            self.image_label.setText("未生成")
            self.image_label.setPixmap(QPixmap())
            return
        pixmap = QPixmap(str(self.image_path))
        if pixmap.isNull():
            self.image_label.setText("画像を読み込めません")
            self.image_label.setPixmap(QPixmap())
            return
        self.pixmap = pixmap
        self._update_pixmap()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self) -> None:
        if self.pixmap is None or self.pixmap.isNull():
            return
        target_size = self.image_label.size()
        scaled = self.pixmap.scaled(
            target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setText("")
        self.image_label.setPixmap(scaled)


class PitchGuideWidget(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(420, 285)
        self.setObjectName("pitchGuide")
        self.pitch_width_m = DEFAULT_PITCH_WIDTH_M
        self.pitch_height_m = DEFAULT_PITCH_HEIGHT_M
        self.selected_label = ""
        self.clicked_labels: list[str] = []
        self.point_order: list[str] = []

    def set_state(self, selected_label: str, clicked_labels: list[str], point_order: list[str]) -> None:
        self.selected_label = selected_label
        self.clicked_labels = list(clicked_labels)
        self.point_order = list(point_order)
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0f1318"))

        margin = 24
        available = self.rect().adjusted(margin, margin, -margin, -margin)
        scale = min(available.width() / self.pitch_width_m, available.height() / self.pitch_height_m)
        pitch_w = self.pitch_width_m * scale
        pitch_h = self.pitch_height_m * scale
        left = available.left() + (available.width() - pitch_w) / 2.0
        top = available.top() + (available.height() - pitch_h) / 2.0
        pitch_rect = QRectF(left, top, pitch_w, pitch_h)

        def pt(x_m: float, y_m: float) -> QPointF:
            return QPointF(left + x_m * scale, top + y_m * scale)

        def rect(x_m: float, y_m: float, w_m: float, h_m: float) -> QRectF:
            p = pt(x_m, y_m)
            return QRectF(p.x(), p.y(), w_m * scale, h_m * scale)

        line_pen = QPen(QColor("#d8f3dc"), 2)
        thin_pen = QPen(QColor("#95d5b2"), 1)
        painter.setPen(line_pen)
        painter.setBrush(QColor("#173d2b"))
        painter.drawRect(pitch_rect)
        painter.setPen(thin_pen)
        painter.drawLine(pt(self.pitch_width_m / 2.0, 0), pt(self.pitch_width_m / 2.0, self.pitch_height_m))
        painter.drawEllipse(pt(self.pitch_width_m / 2.0, self.pitch_height_m / 2.0), 9.15 * scale, 9.15 * scale)
        painter.setBrush(QColor("#ffd166"))
        painter.drawEllipse(pt(self.pitch_width_m / 2.0, self.pitch_height_m / 2.0), 4, 4)

        penalty_top = (self.pitch_height_m - PENALTY_AREA_WIDTH_M) / 2.0
        goal_area_top = (self.pitch_height_m - GOAL_AREA_WIDTH_M) / 2.0
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(line_pen)
        painter.drawRect(rect(0, penalty_top, PENALTY_AREA_DEPTH_M, PENALTY_AREA_WIDTH_M))
        painter.drawRect(rect(self.pitch_width_m - PENALTY_AREA_DEPTH_M, penalty_top, PENALTY_AREA_DEPTH_M, PENALTY_AREA_WIDTH_M))
        painter.drawRect(rect(0, goal_area_top, GOAL_AREA_DEPTH_M, GOAL_AREA_WIDTH_M))
        painter.drawRect(rect(self.pitch_width_m - GOAL_AREA_DEPTH_M, goal_area_top, GOAL_AREA_DEPTH_M, GOAL_AREA_WIDTH_M))
        painter.setPen(QColor("#ffd166"))
        painter.drawText(pt(1.2, 4.0), "left_goal")
        painter.drawText(pt(self.pitch_width_m - 17.0, 4.0), "right_goal")
        painter.setPen(QColor("#c9d1d9"))
        painter.drawText(pt(self.pitch_width_m / 2.0 + 1.0, 4.0), "center line")

        presets = pitch_point_presets(self.pitch_width_m, self.pitch_height_m)
        clicked = set(self.clicked_labels)
        visible = list(dict.fromkeys([*self.point_order, self.selected_label]))
        for label in visible:
            if label not in presets:
                continue
            x_m, y_m = presets[label]
            p = pt(x_m, y_m)
            is_selected = label == self.selected_label
            is_clicked = label in clicked
            if is_selected:
                color = QColor("#ff4d6d")
                radius = 7
            elif is_clicked:
                color = QColor("#2ea043")
                radius = 5
            else:
                color = QColor("#8b949e")
                radius = 4
            painter.setPen(QPen(QColor("#0f1318"), 2))
            painter.setBrush(color)
            painter.drawEllipse(p, radius + 2, radius + 2)
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.drawEllipse(p, radius, radius)
            index = self.point_order.index(label) + 1 if label in self.point_order else None
            if index is not None:
                painter.setPen(QColor("#ffffff"))
                painter.drawText(p + QPointF(8, -8), str(index))

        painter.setPen(QColor("#e6edf3"))
        painter.drawText(self.rect().adjusted(12, 8, -12, -8), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, "selected: " + (self.selected_label or "-"))


def make_group(title: str, body: QWidget) -> QGroupBox:
    group = QGroupBox(title)
    layout = QVBoxLayout(group)
    layout.addWidget(body)
    return group
