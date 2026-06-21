from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QPlainTextEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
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


def make_group(title: str, body: QWidget) -> QGroupBox:
    group = QGroupBox(title)
    layout = QVBoxLayout(group)
    layout.addWidget(body)
    return group
