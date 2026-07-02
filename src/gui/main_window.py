from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QApplication,
    QWidget,
    QToolBox,
)
from shiboken6 import isValid as is_qt_object_valid

from src.cli.commands import python_script_command
from src.pitch_calibration import (
    DEFAULT_RECOMMENDED_POINT_LABELS,
    PITCH_POINT_DESCRIPTIONS_JA,
    PITCH_POINT_LABELS,
    create_calibration_from_points,
)
from src.project.project_io import (
    get_project_paths,
    list_project_runs,
    load_project,
    path_for_project_json,
    resolve_project_path,
    save_project,
)
from src.utils import AppError

from .theme import app_stylesheet
from .video_preview import VideoPreviewWidget
from .widgets import (
    CardWidget,
    FilePicker,
    ImageGrid,
    ImagePreviewWidget,
    KeyValuePanel,
    MetricCard,
    PitchGuideWidget,
    ReadOnlyTextBox,
    SectionHeader,
    StatusBadge,
    StatusLabel,
    SummaryCard,
    RunSelectorBar,
)
from .worker import CommandWorker


class MainWindow(QMainWindow):
    def __init__(self, project_root: Path) -> None:
        super().__init__()
        self.project_root = project_root
        self.current_project: dict | None = None
        self.current_project_dir: Path | None = None
        self.worker: CommandWorker | None = None
        self.command_history: list[str] = []
        self.loaded_preview_video_path: Path | None = None
        self.python_executable = self.resolve_python_executable()
        self.environment_report_text = ""
        self.environment_stdout_buffer = ""
        self.environment_stderr_buffer = ""
        self.gui_calibration_points: list[dict] = []

        self.setWindowTitle("Soccer Player Tracker MVP")
        self._build_ui()
        self._apply_dark_theme()
        self.append_log(f"[INFO] 使用Python: {self.python_executable}")
        self.append_log("[INFO] UTF-8確認: 日本語ログテスト")
        self.refresh_project_list()
        self.refresh_state()

    def _build_ui(self) -> None:
        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        top = QWidget()
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)

        self.step_list = QListWidget()
        for title in ["Project", "Environment", "Tracking", "Calibration", "Analysis", "Results"]:
            self.step_list.addItem(QListWidgetItem(title))
        sidebar_labels = {
            "Project": "📁  Project",
            "Environment": "🖥  Environment",
            "Tracking": "🎯  Tracking",
            "Calibration": "📐  Calibration",
            "Analysis": "📊  Analysis",
            "Results": "✅  Results",
        }
        for index in range(self.step_list.count()):
            item = self.step_list.item(index)
            item.setText(sidebar_labels.get(item.text(), item.text()))
        self.step_list.setFixedWidth(220)
        self.step_list.setSpacing(4)
        self.step_list.currentRowChanged.connect(self._switch_page)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_project_page())
        self.stack.addWidget(self._build_environment_page())
        self.stack.addWidget(self._build_tracking_page())
        self.stack.addWidget(self._build_calibration_page())
        self.stack.addWidget(self._build_analysis_page())
        self.stack.addWidget(self._build_results_page())

        top_layout.addWidget(self.step_list)
        top_layout.addWidget(self.stack, 1)

        self.log_console = QPlainTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setPlaceholderText("実行したコマンド、stdout、stderr、エラーがここに表示されます。")
        log_group = QGroupBox("Log Console")
        log_layout = QVBoxLayout(log_group)
        log_header = QHBoxLayout()
        self.python_path_label = QLabel(f"使用Python: {self.python_executable}")
        self.python_path_label.setWordWrap(True)
        self.toggle_log_button = QPushButton("ログを隠す")
        self.toggle_log_button.clicked.connect(self.toggle_log_console)
        log_header.addWidget(self.python_path_label, 1)
        log_header.addWidget(self.toggle_log_button)
        log_layout.addLayout(log_header)
        log_layout.addWidget(self.log_console)

        vertical_splitter.addWidget(top)
        vertical_splitter.addWidget(log_group)
        vertical_splitter.setSizes([560, 220])
        root_layout.addWidget(vertical_splitter)

        self.setCentralWidget(central)
        self.step_list.setCurrentRow(0)

    def resolve_python_executable(self) -> str:
        venv_python = self.project_root / ".venv" / "Scripts" / "python.exe"
        if venv_python.exists():
            return str(venv_python)
        return sys.executable


    def _build_project_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(12)
        layout.addWidget(SectionHeader("Project", "Video / Run の確認とプロジェクト作成"))

        top_row = QHBoxLayout()

        create_box = QGroupBox("New Project")
        create_layout = QFormLayout(create_box)
        self.project_name_edit = QComboBox()
        self.project_name_edit.setEditable(True)
        self.project_name_edit.lineEdit().setPlaceholderText("match_001")
        self.video_picker = FilePicker("動画ファイルを選択", "Video files (*.mp4 *.mov *.avi);;All files (*.*)")
        self.copy_video_check = QCheckBox("動画を project/source/ にコピーする")
        self.create_project_button = QPushButton("プロジェクト作成")
        self.create_project_button.clicked.connect(self.create_project)
        create_layout.addRow("Project Name", self.project_name_edit)
        create_layout.addRow("Video", self.video_picker)
        create_layout.addRow("", self.copy_video_check)
        create_layout.addRow("", self.create_project_button)

        open_box = QGroupBox("Open Project")
        open_layout = QVBoxLayout(open_box)
        open_row = QHBoxLayout()
        self.project_combo = QComboBox()
        self.refresh_projects_button = QPushButton("更新")
        self.open_project_button = QPushButton("開く")
        self.open_project_json_button = QPushButton("project.jsonを選択")
        self.video_probe_button = QPushButton("Video Probe")
        self.refresh_projects_button.clicked.connect(self.refresh_project_list)
        self.open_project_button.clicked.connect(self.open_selected_project)
        self.open_project_json_button.clicked.connect(self.open_project_json_dialog)
        self.video_probe_button.clicked.connect(self.run_video_probe)
        open_row.addWidget(self.project_combo, 1)
        open_row.addWidget(self.refresh_projects_button)
        open_row.addWidget(self.open_project_button)
        open_layout.addLayout(open_row)
        open_layout.addWidget(self.open_project_json_button)
        open_layout.addWidget(self.video_probe_button)

        top_row.addWidget(create_box, 1)
        top_row.addWidget(open_box, 1)

        self.project_overview = KeyValuePanel(
            "Project Overview",
            [
                ("video_filename", "Video"),
                ("frame_size", "Resolution"),
                ("fps", "FPS"),
                ("duration", "Duration"),
                ("current_run", "Current Run"),
                ("8k_hint", "8K Hint"),
            ],
        )
        self.project_json_view = ReadOnlyTextBox("project.json")
        self.project_json_view.setMinimumHeight(220)
        self.project_json_toggle_button = QPushButton("project.json を表示")
        self.project_json_toggle_button.clicked.connect(self.toggle_project_json_view)
        self.project_json_view.hide()

        advanced_box = QGroupBox("Advanced")
        advanced_layout = QVBoxLayout(advanced_box)
        advanced_layout.addWidget(self.project_json_toggle_button)
        advanced_layout.addWidget(self.project_json_view)

        layout.addLayout(top_row)
        layout.addWidget(self.project_overview)
        layout.addWidget(advanced_box, 1)
        return page

    def _build_environment_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(SectionHeader("Environment", "Python / CUDA / GPU 診断"))

        action_box = QGroupBox("環境診断")
        action_layout = QHBoxLayout(action_box)
        self.environment_run_button = QPushButton("環境診断を実行")
        self.environment_copy_button = QPushButton("診断結果をコピー")
        self.environment_save_button = QPushButton("診断結果をlogs/environment_check.txtに保存")
        self.environment_run_button.clicked.connect(self.run_environment_check)
        self.environment_copy_button.clicked.connect(self.copy_environment_report)
        self.environment_save_button.clicked.connect(self.save_environment_report)
        action_layout.addWidget(self.environment_run_button)
        action_layout.addWidget(self.environment_copy_button)
        action_layout.addWidget(self.environment_save_button)
        action_layout.addStretch(1)

        self.environment_cards = {
            "python": MetricCard("Python", "", "使用実行ファイル"),
            "cuda_available": MetricCard("CUDA", "", "GPU推論可否"),
            "gpu_name": MetricCard("GPU", "", "検出GPU"),
            "venv_exists": MetricCard(".venv", "", "仮想環境"),
        }
        environment_cards_box = QGroupBox("Environment Status")
        environment_cards_layout = QGridLayout(environment_cards_box)
        for index, card in enumerate(self.environment_cards.values()):
            environment_cards_layout.addWidget(card, 0, index)

        self.environment_panel = KeyValuePanel(
            "診断概要",
            [
                ("python", "使用Python"),
                ("python_version", "Python version"),
                ("torch_version", "torch version"),
                ("cuda_available", "CUDA available"),
                ("gpu_name", "GPU name"),
                ("ultralytics_version", "ultralytics version"),
                ("opencv_version", "opencv version"),
                ("project_root", "プロジェクトルート"),
                ("venv_exists", ".venv存在確認"),
                ("requirements", "requirements主要ライブラリ確認"),
            ],
        )
        self.environment_output = ReadOnlyTextBox("環境診断結果")
        self.environment_output.setMinimumHeight(240)
        self.environment_panel.set_values(
            {
                "python": self.python_executable,
                "project_root": self.project_root,
                "venv_exists": "あり" if (self.project_root / ".venv").exists() else "なし",
            }
        )

        layout.addWidget(action_box)
        layout.addWidget(environment_cards_box)
        layout.addWidget(self.environment_panel)
        layout.addWidget(self.environment_output, 1)
        return page


    def _build_tracking_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(12)

        self.tracking_project_label = QLabel("プロジェクト未選択")
        self.tracking_run_name_combo = QComboBox()
        self.tracking_run_name_combo.setEditable(True)
        self.tracking_run_name_combo.lineEdit().setPlaceholderText("例: yolo_s_botsort_strict")
        self.tracking_run_name_combo.currentTextChanged.connect(self.refresh_state)
        self.tracking_preset_combo = QComboBox()
        self.tracking_preset_combo.addItems(["", "quick_test_300", "quality_test_600", "high_quality_1200", "full_run_safe"])
        self.tracking_preset_desc = QLabel("Preset empty = manual settings")
        self.tracking_preset_desc.setWordWrap(True)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems(["yolov8n.pt", "yolov8s.pt"])
        self.device_combo = QComboBox()
        self.device_combo.addItems(["cpu", "cuda"])
        self.tracker_combo = QComboBox()
        self.tracker_combo.setEditable(True)
        self.tracker_combo.addItems(["bytetrack.yaml", "botsort.yaml"])
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(320, 4096)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(1280)
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setValue(0.25)
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.10, 0.99)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setDecimals(2)
        self.iou_spin.setValue(0.70)
        self.target_team_combo = QComboBox()
        self.target_team_combo.addItems(["team_a", "team_b"])
        self.max_pixel_jump_spin = QSpinBox()
        self.max_pixel_jump_spin.setRange(0, 100000)
        self.max_pixel_jump_spin.setSpecialValueText("0 = auto")
        self.max_pixel_jump_spin.setValue(0)
        self.min_target_score_spin = QDoubleSpinBox()
        self.min_target_score_spin.setRange(0.05, 0.99)
        self.min_target_score_spin.setSingleStep(0.05)
        self.min_target_score_spin.setDecimals(2)
        self.min_target_score_spin.setValue(0.45)
        self.referee_filter_check = QCheckBox("referee filter ON")
        self.referee_filter_check.setChecked(True)
        self.team_filter_check = QCheckBox("team filter ON")
        self.team_filter_check.setChecked(True)
        self.strict_target_lock_check = QCheckBox("strict target lock ON")
        self.strict_target_lock_check.setChecked(False)
        self.debug_frames_check = QCheckBox("debug frame保存 ON")
        self.debug_frames_check.setChecked(True)
        self.start_frame_spin = QSpinBox()
        self.start_frame_spin.setRange(0, 2_000_000_000)
        self.max_frames_spin = QSpinBox()
        self.max_frames_spin.setRange(0, 2_000_000_000)
        self.max_frames_spin.setSpecialValueText("0 = 最後まで")
        self.run_tracking_button = QPushButton("トラッキング実行")
        self.run_tracking_button.clicked.connect(self.run_tracking)

        basic_widget = QWidget()
        basic_form = QFormLayout(basic_widget)
        basic_form.addRow("Project", self.tracking_project_label)
        basic_form.addRow("Run Name", self.tracking_run_name_combo)
        basic_form.addRow("8K Preset", self.tracking_preset_combo)
        basic_form.addRow("", self.tracking_preset_desc)
        basic_form.addRow("Model", self.model_combo)
        basic_form.addRow("Device", self.device_combo)
        basic_form.addRow("Tracker", self.tracker_combo)
        basic_form.addRow("Target Team", self.target_team_combo)
        basic_form.addRow("Start Frame", self.start_frame_spin)
        basic_form.addRow("Max Frames", self.max_frames_spin)
        basic_form.addRow("", self.run_tracking_button)

        advanced_widget = QWidget()
        advanced_form = QFormLayout(advanced_widget)
        advanced_form.addRow("imgsz", self.imgsz_spin)
        advanced_form.addRow("conf", self.conf_spin)
        advanced_form.addRow("iou", self.iou_spin)
        advanced_form.addRow("max pixel jump", self.max_pixel_jump_spin)
        advanced_form.addRow("min target score", self.min_target_score_spin)
        advanced_form.addRow("", self.referee_filter_check)
        advanced_form.addRow("", self.team_filter_check)
        advanced_form.addRow("", self.strict_target_lock_check)
        advanced_form.addRow("", self.debug_frames_check)

        settings_toolbox = QToolBox()
        settings_toolbox.addItem(basic_widget, "Basic Settings")
        settings_toolbox.addItem(advanced_widget, "Advanced Settings")

        self.tracking_status = KeyValuePanel(
            "Target / Output Status",
            [
                ("result_exists", "result.mp4"),
                ("tracks_exists", "tracks_raw.csv"),
                ("all_tracks_exists", "all_tracks.csv"),
                ("lost_exists", "lost_frames.csv"),
                ("target_profile_exists", "target_profile.json"),
                ("target_team", "target_team"),
                ("tracking_success_rate", "tracking_success_rate"),
                ("lost_frame_count", "lost_frame_count"),
            ],
        )

        self.video_preview = VideoPreviewWidget()
        self.video_preview.start_frame_requested.connect(self.set_start_frame_from_preview)
        self.video_preview.calibration_frame_requested.connect(self.set_calibration_frame_from_preview)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)
        right_layout.addWidget(SectionHeader("Tracking", "開始フレームを確認して対象選手を追跡"))
        right_layout.addWidget(settings_toolbox)
        right_layout.addWidget(self.tracking_status)
        right_layout.addStretch(1)

        layout.addWidget(self.video_preview, 2)
        layout.addWidget(right_panel, 1)
        return page


    def _build_calibration_page(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(12)

        self.calibration_video_preview = VideoPreviewWidget()
        self.calibration_video_preview.setTitle("キャリブレーション用フレーム")
        self.calibration_video_preview.image_clicked.connect(self.add_calibration_image_point)
        self.calibration_video_preview.calibration_frame_requested.connect(self.set_calibration_frame_from_preview)
        self.calibration_video_preview.start_frame_requested.connect(self.set_start_frame_from_preview)

        self.calibration_progress_cards = {
            "points": MetricCard("Calibration Progress", "", "最低4点 / 推奨8点以上"),
            "quality": MetricCard("Quality", "", "保存後に評価"),
            "error": MetricCard("Reprojection Error", "px", "mean / max"),
        }
        progress_box = QGroupBox("Calibration Progress")
        progress_layout = QGridLayout(progress_box)
        for index, card in enumerate(self.calibration_progress_cards.values()):
            progress_layout.addWidget(card, 0, index)

        form_box = QGroupBox("Point Workflow")
        form = QFormLayout(form_box)
        self.calibration_project_label = QLabel("プロジェクト未選択")
        self.calibration_frame_spin = QSpinBox()
        self.calibration_frame_spin.setRange(0, 2_000_000_000)
        self.calibration_point_combo = QComboBox()
        for label in PITCH_POINT_LABELS:
            self.calibration_point_combo.addItem(self.calibration_label_display(label), label)
        self.calibration_point_combo.currentTextChanged.connect(self.update_calibration_guide)
        self.calibration_selected_point_label = QLabel()
        self.calibration_selected_point_label.setWordWrap(True)
        self.add_calibration_point_button = QPushButton("点名を追加")
        self.undo_calibration_point_button = QPushButton("Undo")
        self.clear_calibration_points_button = QPushButton("Clear")
        self.add_calibration_point_button.clicked.connect(self.add_calibration_point_label)
        self.undo_calibration_point_button.clicked.connect(self.undo_calibration_point_label)
        self.clear_calibration_points_button.clicked.connect(self.clear_calibration_point_labels)
        self.calibration_points_list = QListWidget()
        self.calibration_points_list.setMinimumHeight(150)
        for index, label in enumerate(DEFAULT_RECOMMENDED_POINT_LABELS, start=1):
            item = QListWidgetItem(self.numbered_calibration_label(index, label))
            item.setData(Qt.ItemDataRole.UserRole, label)
            self.calibration_points_list.addItem(item)
        self.calibration_points_list.currentRowChanged.connect(lambda _row: self.update_calibration_guide())
        self.calibration_clicked_points_list = QListWidget()
        self.calibration_clicked_points_list.setMinimumHeight(150)
        self.run_calibration_button = QPushButton("Save Calibration")
        self.run_calibration_button.clicked.connect(self.run_calibration)
        self.pitch_config_status = StatusLabel()
        point_button_row = QWidget()
        point_button_layout = QHBoxLayout(point_button_row)
        point_button_layout.setContentsMargins(0, 0, 0, 0)
        point_button_layout.addWidget(self.add_calibration_point_button)
        point_button_layout.addWidget(self.undo_calibration_point_button)
        point_button_layout.addWidget(self.clear_calibration_points_button)
        self.calibration_quality_panel = KeyValuePanel(
            "Quality Details",
            [
                ("calibration_quality", "calibration_quality"),
                ("reprojection_error_mean", "reprojection_error_mean"),
                ("reprojection_error_max", "reprojection_error_max"),
                ("inlier_count", "inlier_count"),
                ("outlier_count", "outlier_count"),
            ],
        )
        self.calibration_quality_warning_label = QLabel("")
        self.calibration_quality_warning_label.setWordWrap(True)
        self.calibration_pitch_guide = PitchGuideWidget()
        self.calibration_click_guide = QLabel(
            "推奨クリック順\n"
            "四隅 → センターライン → ペナルティエリア → ゴールエリア\n\n"
            "最低4点、推奨8点以上。斜め撮影では画面全体に散らしてクリックしてください。"
        )
        self.calibration_click_guide.setWordWrap(True)
        form.addRow("Project", self.calibration_project_label)
        form.addRow("Frame", self.calibration_frame_spin)
        form.addRow("基準点", self.calibration_point_combo)
        form.addRow("次の点", self.calibration_selected_point_label)
        form.addRow("", point_button_row)
        form.addRow("クリック順", self.calibration_points_list)
        form.addRow("クリック済み", self.calibration_clicked_points_list)
        form.addRow("pitch_config.json", self.pitch_config_status)
        form.addRow("", self.run_calibration_button)

        guide_box = QGroupBox("Pitch Guide")
        guide_layout = QVBoxLayout(guide_box)
        guide_layout.addWidget(self.calibration_pitch_guide)
        guide_layout.addWidget(self.calibration_click_guide)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)
        right_layout.addWidget(progress_box)
        right_layout.addWidget(form_box)
        right_layout.addWidget(guide_box)
        right_layout.addWidget(self.calibration_quality_panel)
        right_layout.addWidget(self.calibration_quality_warning_label)
        right_layout.addStretch(1)

        layout.addWidget(self.calibration_video_preview, 2)
        layout.addWidget(right_panel, 1)
        self.update_calibration_guide()
        return page


    def _build_analysis_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(SectionHeader("Analysis", "上から順に実行する解析パイプライン"))

        selector_box = QGroupBox("Run Context")
        selector_layout = QHBoxLayout(selector_box)
        self.analysis_project_label = QLabel("プロジェクト未選択")
        self.analysis_run_combo = QComboBox()
        self.analysis_run_combo.currentIndexChanged.connect(self.refresh_state)
        selector_layout.addWidget(QLabel("Project"))
        selector_layout.addWidget(self.analysis_project_label, 1)
        selector_layout.addWidget(QLabel("Run"))
        selector_layout.addWidget(self.analysis_run_combo)

        self.interpolation_max_gap_spin = QSpinBox()
        self.interpolation_max_gap_spin.setRange(1, 10000)
        self.interpolation_max_gap_spin.setValue(15)
        self.interpolation_smooth_window_spin = QSpinBox()
        self.interpolation_smooth_window_spin.setRange(1, 101)
        self.interpolation_smooth_window_spin.setSingleStep(2)
        self.interpolation_smooth_window_spin.setValue(5)
        self.clip_pre_sec_spin = QDoubleSpinBox()
        self.clip_pre_sec_spin.setRange(0.0, 60.0)
        self.clip_pre_sec_spin.setSingleStep(0.5)
        self.clip_pre_sec_spin.setValue(3.0)
        self.clip_post_sec_spin = QDoubleSpinBox()
        self.clip_post_sec_spin.setRange(0.0, 60.0)
        self.clip_post_sec_spin.setSingleStep(0.5)
        self.clip_post_sec_spin.setValue(3.0)

        self.run_interpolation_button = QPushButton("Lost補間を実行")
        self.run_interpolation_button.clicked.connect(self.run_interpolation)
        self.run_analysis_button = QPushButton("Analyze Track")
        self.run_analysis_button.clicked.connect(self.run_analysis)
        self.run_analysis_report_button = QPushButton("Generate Report")
        self.run_analysis_report_button.clicked.connect(self.run_analysis_report)
        self.run_comparison_button = QPushButton("比較レポート生成")
        self.run_comparison_button.clicked.connect(self.run_comparison)
        self.run_clips_button = QPushButton("Generate Clips")
        self.run_clips_button.clicked.connect(self.run_generate_clips)
        self.run_match_analysis_button = QPushButton("Match Analysis")
        self.run_match_analysis_button.clicked.connect(self.run_match_analysis)
        self.run_match_validation_button = QPushButton("Validate Match Analysis")
        self.run_match_validation_button.clicked.connect(self.run_match_validation)
        self.run_standardize_players_button = QPushButton("Standardize Player Tracks")
        self.run_standardize_players_button.clicked.connect(self.run_standardize_players)
        self.run_tracking_evaluation_button = QPushButton("Evaluate Tracking")
        self.run_tracking_evaluation_button.clicked.connect(self.run_tracking_evaluation)
        self.run_ball_annotation_button = QPushButton("Ball Annotation")
        self.run_ball_annotation_button.clicked.connect(self.run_ball_annotation)
        self.run_ball_track_button = QPushButton("Ball Track生成")
        self.run_ball_track_button.clicked.connect(self.run_ball_track_generation)

        self.interpolation_status = StatusLabel()
        self.clips_status = StatusLabel()
        self.analysis_pipeline_badges = {
            "interpolation": StatusBadge("未生成"),
            "analyze": StatusBadge("未生成"),
            "report": StatusBadge("未生成"),
            "clips": StatusBadge("未生成"),
        }

        interpolation_settings = QWidget()
        interpolation_form = QFormLayout(interpolation_settings)
        interpolation_form.addRow("max_gap_frames", self.interpolation_max_gap_spin)
        interpolation_form.addRow("smooth_window", self.interpolation_smooth_window_spin)

        clip_settings = QWidget()
        clip_form = QFormLayout(clip_settings)
        clip_form.addRow("pre-sec", self.clip_pre_sec_spin)
        clip_form.addRow("post-sec", self.clip_post_sec_spin)

        pipeline_box = QGroupBox("Pipeline")
        pipeline_layout = QVBoxLayout(pipeline_box)
        pipeline_layout.addWidget(
            self._make_pipeline_step(
                "1. Lost Interpolation",
                "lost区間を後処理で補間し、tracks_interpolated.csvを生成します。",
                self.run_interpolation_button,
                self.analysis_pipeline_badges["interpolation"],
                interpolation_settings,
            )
        )
        pipeline_layout.addWidget(QLabel("↓"))
        pipeline_layout.addWidget(
            self._make_pipeline_step(
                "2. Analyze Track",
                "距離・速度・ゾーン・ポジション・活動量を計算します。",
                self.run_analysis_button,
                self.analysis_pipeline_badges["analyze"],
            )
        )
        pipeline_layout.addWidget(QLabel("↓"))
        pipeline_layout.addWidget(
            self._make_pipeline_step(
                "3. Generate Report",
                "analysis_report.json / analysis_report.mdを生成します。",
                self.run_analysis_report_button,
                self.analysis_pipeline_badges["report"],
            )
        )
        pipeline_layout.addWidget(QLabel("↓"))
        pipeline_layout.addWidget(
            self._make_pipeline_step(
                "4. Generate Clips",
                "最高速度・lost・補間などの確認クリップを生成します。",
                self.run_clips_button,
                self.analysis_pipeline_badges["clips"],
                clip_settings,
            )
        )
        pipeline_layout.addWidget(self.run_comparison_button)
        match_box = QGroupBox("Match Analysis")
        match_layout = QVBoxLayout(match_box)
        match_layout.addWidget(QLabel("全選手候補とボール候補から、保持・パス・チーム形状・プレス指標を研究用に推定します。"))
        match_layout.addWidget(self.run_ball_annotation_button)
        match_layout.addWidget(self.run_ball_track_button)
        match_layout.addWidget(self.run_standardize_players_button)
        match_layout.addWidget(self.run_tracking_evaluation_button)
        match_layout.addWidget(self.run_match_analysis_button)
        match_layout.addWidget(self.run_match_validation_button)
        pipeline_layout.addWidget(match_box)

        self.summary_panel = KeyValuePanel(
            "summary.json",
            [
                ("total_distance_m", "total_distance_m"),
                ("max_speed_km_h", "max_speed_km_h"),
                ("average_speed_km_h", "average_speed_km_h"),
                ("tracking_success_rate", "tracking_success_rate"),
            ],
        )
        self.output_images_list = QListWidget()

        split = QHBoxLayout()
        split.addWidget(pipeline_box, 2)
        side = QVBoxLayout()
        side.addWidget(self.summary_panel)
        side.addWidget(QLabel("outputs内の画像"))
        side.addWidget(self.output_images_list, 1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        split.addWidget(side_widget, 1)

        layout.addWidget(selector_box)
        layout.addLayout(split, 1)
        return page


    def _build_results_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(10)
        layout.addWidget(SectionHeader("Results", "Report Reader"))

        button_row = QHBoxLayout()
        self.reload_results_button = QPushButton("再読み込み")
        self.open_project_folder_button = QPushButton("project folderを開く")
        self.open_outputs_folder_button = QPushButton("outputs folderを開く")
        self.open_cache_folder_button = QPushButton("cache folderを開く")
        self.open_clips_folder_button = QPushButton("clips folderを開く")
        self.open_run_folder_button = QPushButton("run folderを開く")
        self.open_result_video_button = QPushButton("動画を開く")
        self.results_run_combo = QComboBox()
        self.results_run_combo.currentIndexChanged.connect(self.refresh_state)
        self.reload_results_button.clicked.connect(self.reload_results)
        self.open_project_folder_button.clicked.connect(self.open_project_folder)
        self.open_outputs_folder_button.clicked.connect(self.open_outputs_folder)
        self.open_cache_folder_button.clicked.connect(self.open_cache_folder)
        self.open_clips_folder_button.clicked.connect(self.open_clips_folder)
        self.open_run_folder_button.clicked.connect(self.open_run_folder)
        self.open_result_video_button.clicked.connect(self.open_result_video)
        button_row.addWidget(self.reload_results_button)
        button_row.addWidget(QLabel("Run"))
        button_row.addWidget(self.results_run_combo)
        button_row.addWidget(self.open_outputs_folder_button)
        button_row.addWidget(self.open_clips_folder_button)
        button_row.addWidget(self.open_run_folder_button)
        button_row.addWidget(self.open_result_video_button)
        button_row.addStretch(1)

        self.results_project_label = QLabel("プロジェクト未選択")
        layout.addWidget(self.results_project_label)
        layout.addLayout(button_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setSpacing(14)

        self.result_cards = {
            "tracking_success_rate": MetricCard("Tracking Quality", "%", "追跡成功率"),
            "lost_frame_count": MetricCard("Lost Frames", "", "見失いフレーム数"),
            "total_processed_frames": MetricCard("Processed Frames", "", "解析済みフレーム数"),
            "validation_status": MetricCard("Validation", "", "分析値の妥当性"),
            "estimated_position": MetricCard("Estimated Position", "", "推定ポジション"),
            "position_confidence": MetricCard("Position Confidence", "", "ポジション推定の信頼度"),
            "total_distance_m": MetricCard("Total Distance", "m", "総移動距離"),
            "max_speed_km_h": MetricCard("Max Speed", "km/h", "最高速度"),
            "average_speed_km_h": MetricCard("Average Speed", "km/h", "平均速度"),
            "sprint_count": MetricCard("Sprints", "", "スプリント回数"),
            "high_intensity_distance_m": MetricCard("High Intensity", "m", "高強度走行距離"),
            "stopped_time_sec": MetricCard("Stopped Time", "sec", "停止時間"),
            "team_a_count": MetricCard("Team A", "", "分類件数"),
            "team_b_count": MetricCard("Team B", "", "分類件数"),
            "team_unknown_count": MetricCard("Team Unknown", "", "未分類件数"),
            "referee_count": MetricCard("Referee", "", "レフリー候補"),
            "role_unknown_count": MetricCard("Role Unknown", "", "役割未分類"),
            "sam_usage_rate": MetricCard("SAM Usage", "", "SAM利用率"),
            "average_mask_quality_score": MetricCard("Mask Quality", "", "平均マスク品質"),
            "average_mask_person_ratio": MetricCard("Person Ratio", "", "人物領域率"),
            "fatigue_index": MetricCard("Fatigue Index", "", "簡易疲労指標"),
            "position_stability": MetricCard("Position Stability", "", "役割安定度"),
            "direction_change_count": MetricCard("Direction Changes", "", "30度以上"),
            "average_acceleration_m_s2": MetricCard("Average Accel", "m/s2", "平均加速度"),
            "peak_sprint_km_h": MetricCard("Peak Sprint", "km/h", "最高スプリント速度"),
            "ball_detection_rate": MetricCard("Ball Detection", "", "検出率"),
            "ball_coverage_rate": MetricCard("Ball Coverage", "", "手動補間を含むカバー率"),
            "possession_unknown_rate": MetricCard("Possession Unknown", "", "unknown率"),
            "pass_event_count": MetricCard("Pass Events", "", "候補数"),
            "pressing_intensity": MetricCard("Pressing", "", "平均強度"),
            "player_track_count": MetricCard("Player Tracks", "", "標準化track数"),
            "average_players_per_frame": MetricCard("Players / Frame", "", "平均検出人数"),
            "bad_track_rate": MetricCard("Bad Track Rate", "", "品質bad率"),
            "team_unknown_rate": MetricCard("Team Unknown Rate", "", "team_label unknown率"),
        }
        self.comparison_cards = {
            "raw_total_frames": SummaryCard("raw frames"),
            "raw_lost_frame_count": SummaryCard("raw lost"),
            "interpolated_lost_frame_count": SummaryCard("interpolated lost"),
            "lost_reduction_interpolated": SummaryCard("lost reduction"),
            "interpolated_frame_count": SummaryCard("interpolated frames"),
            "raw_success_rate": SummaryCard("raw success"),
            "interpolated_success_rate": SummaryCard("interpolated success"),
            "raw_total_distance_m": SummaryCard("raw distance", "m"),
            "interpolated_total_distance_m": SummaryCard("interpolated distance", "m"),
            "interpolated_max_speed_km_h": SummaryCard("interpolated max speed", "km/h"),
            "interpolated_average_speed_km_h": SummaryCard("interpolated avg speed", "km/h"),
            "interpolated_speed_outlier_count": SummaryCard("interpolated speed outliers"),
            "interpolated_max_jump_distance": SummaryCard("interpolated max jump"),
        }

        self.results_overview = KeyValuePanel(
            "Report Files",
            [
                ("result_video", "result.mp4"),
                ("summary_json", "summary.json"),
                ("analysis_report_json", "analysis_report.json"),
                ("validation_report_json", "validation_report.json"),
                ("zone_statistics_json", "zone_statistics.json"),
                ("position_estimation_json", "position_estimation.json"),
                ("speed_profile_json", "speed_profile.json"),
                ("position_stability_json", "position_stability.json"),
                ("zone_transition_json", "zone_transition.json"),
                ("movement_network_json", "movement_network.json"),
                ("speed_profile_json", "speed_profile.json"),
                ("position_stability_json", "position_stability.json"),
                ("zone_transition_json", "zone_transition.json"),
                ("movement_network_json", "movement_network.json"),
                ("clips_manifest_json", "clips_manifest.json"),
                ("ball_annotations_csv", "ball_annotations.csv"),
                ("ball_autotrack_report_json", "ball_autotrack_report.json"),
                ("ball_interpolation_report_json", "ball_interpolation_report.json"),
                ("players_tracks_standardized_csv", "players_tracks_standardized.csv"),
                ("player_track_quality_report_json", "player_track_quality_report.json"),
                ("tracking_evaluation_report_json", "tracking_evaluation_report.json"),
            ],
        )

        self.result_image_previews = {
            "pitch_trajectory_png": ImagePreviewWidget("Pitch Trajectory"),
            "heatmap_occupancy_png": ImagePreviewWidget("Occupancy Heatmap"),
            "heatmap_movement_png": ImagePreviewWidget("Movement Heatmap"),
            "speed_graph_png": ImagePreviewWidget("Speed Graph"),
            "pitch_calibration_overlay_png": ImagePreviewWidget("Calibration Overlay"),
            "pitch_warp_preview_png": ImagePreviewWidget("Warp Preview"),
            "track_comparison_png": ImagePreviewWidget("Track Comparison"),
            "interpolated_trajectory_png": ImagePreviewWidget("Interpolated Trajectory"),
            "heatmap_png": ImagePreviewWidget("Legacy Heatmap"),
            "trajectory_png": ImagePreviewWidget("Image Trajectory"),
            "direction_map_png": ImagePreviewWidget("Direction Map"),
            "activity_timeline_png": ImagePreviewWidget("Activity Timeline"),
            "acceleration_graph_png": ImagePreviewWidget("Acceleration Graph"),
            "movement_network_png": ImagePreviewWidget("Movement Network"),
            "zone_transition_png": ImagePreviewWidget("Zone Transition"),
            "ball_trajectory_png": ImagePreviewWidget("Ball Trajectory"),
            "possession_graph_png": ImagePreviewWidget("Possession Graph"),
            "pass_network_png": ImagePreviewWidget("Pass Network"),
            "formation_map_png": ImagePreviewWidget("Formation Map"),
            "pressing_graph_png": ImagePreviewWidget("Pressing Graph"),
            "all_players_trajectory_png": ImagePreviewWidget("All Players Trajectory"),
            "team_trajectories_png": ImagePreviewWidget("Team Trajectories"),
            "player_track_quality_png": ImagePreviewWidget("Player Track Quality"),
            "player_presence_timeline_png": ImagePreviewWidget("Player Presence Timeline"),
        }
        for key in [
            "pitch_trajectory_png",
            "heatmap_occupancy_png",
            "heatmap_movement_png",
            "speed_graph_png",
            "direction_map_png",
            "activity_timeline_png",
            "movement_network_png",
            "acceleration_graph_png",
            "zone_transition_png",
            "ball_trajectory_png",
            "possession_graph_png",
            "pass_network_png",
            "formation_map_png",
            "pressing_graph_png",
            "all_players_trajectory_png",
            "team_trajectories_png",
            "player_track_quality_png",
            "player_presence_timeline_png",
        ]:
            self.result_image_previews[key].image_label.setMinimumSize(540, 320)

        self.result_files_list = QListWidget()
        self.runs_list = QListWidget()
        self.runs_list.setMinimumHeight(100)
        self.clips_manifest_list = QListWidget()
        self.clips_manifest_list.setMinimumHeight(140)
        self.command_history_box = ReadOnlyTextBox("実行したコマンド履歴")
        self.command_history_box.setMinimumHeight(160)

        player_box = QGroupBox("Player Summary")
        player_layout = QGridLayout(player_box)
        for index, key in enumerate(
            ["estimated_position", "total_distance_m", "average_speed_km_h", "max_speed_km_h", "sprint_count", "fatigue_index"]
        ):
            player_layout.addWidget(self.result_cards[key], index // 3, index % 3)

        heatmap_box = QGroupBox("Heatmap")
        heatmap_layout = QGridLayout(heatmap_box)
        heatmap_layout.addWidget(self.result_image_previews["heatmap_occupancy_png"], 0, 0)
        heatmap_layout.addWidget(self.result_image_previews["heatmap_movement_png"], 0, 1)
        heatmap_layout.addWidget(self.result_image_previews["heatmap_png"], 1, 0, 1, 2)

        trajectory_box = QGroupBox("Trajectory")
        trajectory_layout = QGridLayout(trajectory_box)
        trajectory_layout.addWidget(self.result_image_previews["pitch_trajectory_png"], 0, 0)
        trajectory_layout.addWidget(self.result_image_previews["interpolated_trajectory_png"], 0, 1)

        speed_box = QGroupBox("Speed Graph")
        speed_layout = QVBoxLayout(speed_box)
        speed_layout.addWidget(self.result_image_previews["speed_graph_png"])
        speed_layout.addWidget(self.result_image_previews["acceleration_graph_png"])

        position_box = QGroupBox("Position Estimation")
        position_layout = QGridLayout(position_box)
        for index, key in enumerate(["estimated_position", "position_confidence", "position_stability", "high_intensity_distance_m", "stopped_time_sec"]):
            position_layout.addWidget(self.result_cards[key], index // 2, index % 2)

        zone_box = QGroupBox("Zone Statistics / Comparison")
        zone_layout = QGridLayout(zone_box)
        for index, card in enumerate(self.comparison_cards.values()):
            zone_layout.addWidget(card, index // 3, index % 3)
        zone_layout.addWidget(self.result_image_previews["zone_transition_png"], 5, 0, 1, 2)
        zone_layout.addWidget(self.result_image_previews["movement_network_png"], 5, 2)

        movement_box = QGroupBox("Movement Analytics")
        movement_layout = QGridLayout(movement_box)
        for index, key in enumerate(["direction_change_count", "average_acceleration_m_s2", "peak_sprint_km_h"]):
            movement_layout.addWidget(self.result_cards[key], 0, index)
        movement_layout.addWidget(self.result_image_previews["direction_map_png"], 1, 0)
        movement_layout.addWidget(self.result_image_previews["activity_timeline_png"], 1, 1, 1, 2)

        match_box = QGroupBox("Match Analysis Summary")
        match_layout = QGridLayout(match_box)
        for index, key in enumerate(["ball_detection_rate", "ball_coverage_rate", "possession_unknown_rate", "pass_event_count", "pressing_intensity"]):
            match_layout.addWidget(self.result_cards[key], 0, index)
        match_layout.addWidget(self.result_image_previews["ball_trajectory_png"], 1, 0)
        match_layout.addWidget(self.result_image_previews["possession_graph_png"], 1, 1)
        match_layout.addWidget(self.result_image_previews["pass_network_png"], 1, 2)
        match_layout.addWidget(self.result_image_previews["formation_map_png"], 2, 0)
        match_layout.addWidget(self.result_image_previews["pressing_graph_png"], 2, 1)

        multi_player_box = QGroupBox("Multi Player Tracking")
        multi_player_layout = QGridLayout(multi_player_box)
        for index, key in enumerate(["player_track_count", "average_players_per_frame", "bad_track_rate", "team_unknown_rate"]):
            multi_player_layout.addWidget(self.result_cards[key], 0, index)
        multi_player_layout.addWidget(self.result_image_previews["all_players_trajectory_png"], 1, 0)
        multi_player_layout.addWidget(self.result_image_previews["team_trajectories_png"], 1, 1)
        multi_player_layout.addWidget(self.result_image_previews["player_track_quality_png"], 2, 0)
        multi_player_layout.addWidget(self.result_image_previews["player_presence_timeline_png"], 2, 1)

        validation_box = QGroupBox("Validation")
        validation_layout = QGridLayout(validation_box)
        for index, key in enumerate(["validation_status", "tracking_success_rate", "lost_frame_count", "total_processed_frames"]):
            validation_layout.addWidget(self.result_cards[key], 0, index)

        support_box = QGroupBox("SAM / Team / Role Summary")
        support_layout = QGridLayout(support_box)
        for index, key in enumerate(
            [
                "sam_usage_rate",
                "average_mask_quality_score",
                "average_mask_person_ratio",
                "team_a_count",
                "team_b_count",
                "team_unknown_count",
                "referee_count",
                "role_unknown_count",
            ]
        ):
            support_layout.addWidget(self.result_cards[key], index // 4, index % 4)

        calibration_box = QGroupBox("Calibration Preview")
        calibration_layout = QGridLayout(calibration_box)
        calibration_layout.addWidget(self.result_image_previews["pitch_calibration_overlay_png"], 0, 0)
        calibration_layout.addWidget(self.result_image_previews["pitch_warp_preview_png"], 0, 1)

        content_layout.addWidget(player_box)
        content_layout.addWidget(heatmap_box)
        content_layout.addWidget(trajectory_box)
        content_layout.addWidget(speed_box)
        content_layout.addWidget(movement_box)
        content_layout.addWidget(position_box)
        content_layout.addWidget(match_box)
        content_layout.addWidget(multi_player_box)
        content_layout.addWidget(zone_box)
        content_layout.addWidget(validation_box)
        content_layout.addWidget(support_box)
        content_layout.addWidget(calibration_box)
        content_layout.addWidget(self.results_overview)
        content_layout.addWidget(QLabel("生成クリップ"))
        content_layout.addWidget(self.clips_manifest_list)
        content_layout.addWidget(QLabel("runs一覧"))
        content_layout.addWidget(self.runs_list)
        content_layout.addWidget(QLabel("主要ファイル"))
        content_layout.addWidget(self.result_files_list)
        content_layout.addWidget(QLabel("コマンド履歴"))
        content_layout.addWidget(self.command_history_box)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        return page

    def _switch_page(self, row: int) -> None:
        if row >= 0:
            self.stack.setCurrentIndex(row)

    def refresh_project_list(self) -> None:
        self.project_combo.clear()
        projects_root = self.project_root / "projects"
        if not projects_root.exists():
            return
        for project_json in sorted(projects_root.glob("*/project.json")):
            self.project_combo.addItem(project_json.parent.name, str(project_json.parent))

    def create_project(self) -> None:
        name = self.project_name_edit.currentText().strip()
        video = self.video_picker.path()
        if not name:
            self.warn("プロジェクト名を入力してください。")
            return
        if not video:
            self.warn("動画ファイルを選択してください。")
            return
        command = python_script_command(self.python_executable, "create_project.py", "--name", name, "--video", video)
        if self.copy_video_check.isChecked():
            command.append("--copy-video")
        self.run_command(command, on_success=lambda: self.load_project_by_ref(self.project_root / "projects" / name))

    def run_video_probe(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "video_probe.py",
            "--project",
            str(self.current_project_dir),
        )
        self.run_command(command, on_success=self.reload_current_project)

    def open_selected_project(self) -> None:
        project_dir = self.project_combo.currentData()
        if not project_dir:
            self.warn("開くプロジェクトを選択してください。")
            return
        self.load_project_by_ref(project_dir)

    def open_project_json_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "project.jsonを選択",
            str(self.project_root / "projects"),
            "Project JSON (project.json);;JSON files (*.json);;All files (*.*)",
        )
        if selected:
            self.load_project_by_ref(selected)

    def load_project_by_ref(self, project_ref: str | Path) -> None:
        try:
            project, project_dir = load_project(project_ref)
        except AppError as exc:
            self.warn(str(exc))
            self.append_log(f"[ERROR] {exc}")
            return
        except Exception as exc:
            self.warn(f"project.jsonを読み込めませんでした: {exc}")
            self.append_log(f"[ERROR] project.jsonを読み込めませんでした: {exc}")
            return
        self.current_project = project
        self.current_project_dir = project_dir
        self.gui_calibration_points = []
        self.append_log(f"[INFO] プロジェクトを開きました: {project_dir}")
        self.refresh_project_list()
        self.refresh_run_controls()
        self.refresh_state()

    def refresh_run_controls(self) -> None:
        if self.current_project_dir is None:
            return
        runs = list_project_runs(self.current_project_dir)
        current_tracking = self.tracking_run_name_combo.currentText().strip()
        current_analysis = self.current_analysis_run_name()
        current_results = self.current_results_run_name()

        self.tracking_run_name_combo.blockSignals(True)
        self.tracking_run_name_combo.clear()
        self.tracking_run_name_combo.addItems(runs)
        self.tracking_run_name_combo.setCurrentText(current_tracking)
        self.tracking_run_name_combo.blockSignals(False)

        for combo, current in [(self.analysis_run_combo, current_analysis), (self.results_run_combo, current_results)]:
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("project root", "")
            for run_name in runs:
                combo.addItem(run_name, run_name)
            if current:
                index = combo.findData(current)
                combo.setCurrentIndex(index if index >= 0 else 0)
            else:
                combo.setCurrentIndex(0)
            combo.blockSignals(False)

    def current_tracking_run_name(self) -> str | None:
        text = self.tracking_run_name_combo.currentText().strip()
        return text or None

    def current_analysis_run_name(self) -> str | None:
        value = self.analysis_run_combo.currentData()
        return str(value) if value else None

    def current_results_run_name(self) -> str | None:
        value = self.results_run_combo.currentData()
        return str(value) if value else None


    def numbered_calibration_label(self, index: int, label: str) -> str:
        circled = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
        number = circled[index - 1] if 1 <= index <= len(circled) else f"{index}."
        return f"{number} {self.calibration_label_display(label)}"

    def _make_pipeline_step(
        self,
        title: str,
        description: str,
        button: QPushButton,
        badge: StatusBadge,
        settings: QWidget | None = None,
    ) -> QWidget:
        card = CardWidget()
        header = QHBoxLayout()
        title_label = QLabel(title)
        title_label.setObjectName("sectionTitle")
        description_label = QLabel(description)
        description_label.setWordWrap(True)
        header.addWidget(title_label, 1)
        header.addWidget(badge)
        card.addLayout(header)
        card.addWidget(description_label)
        if settings is not None:
            card.addWidget(settings)
        card.addWidget(button)
        return card

    def update_analysis_pipeline_statuses(self, paths: dict[str, Path] | None) -> None:
        if not hasattr(self, "analysis_pipeline_badges"):
            return
        states = {
            "interpolation": bool(paths and paths["tracks_interpolated_csv"].exists()),
            "analyze": bool(paths and (paths["summary_json"].exists() or paths["track_analyzed_csv"].exists())),
            "report": bool(paths and paths["analysis_report_json"].exists()),
            "clips": bool(paths and paths["clips_manifest_json"].exists()),
        }
        for key, exists in states.items():
            self.analysis_pipeline_badges[key].set_state("ok" if exists else "unknown", "完了" if exists else "未生成")

    def _format_project_duration(self, project: dict) -> str:
        try:
            fps = float(project.get("fps") or 0)
            total_frames = float(project.get("total_frames") or 0)
            if fps <= 0 or total_frames <= 0:
                return "-"
            seconds = total_frames / fps
            minutes = int(seconds // 60)
            remain = seconds - minutes * 60
            return f"{minutes:02d}:{remain:04.1f}"
        except (TypeError, ValueError):
            return "-"

    def _update_calibration_progress_cards(self, values: dict | None = None) -> None:
        if not hasattr(self, "calibration_progress_cards"):
            return
        total = self.calibration_points_list.count() if hasattr(self, "calibration_points_list") else len(DEFAULT_RECOMMENDED_POINT_LABELS)
        clicked = len(self.gui_calibration_points)
        point_status = "ok" if clicked >= 8 else "warning" if clicked >= 4 else "unknown"
        self.calibration_progress_cards["points"].set_value(f"{clicked} / {max(total, 4)} points", status=point_status)
        quality = "-"
        mean_error = None
        max_error = None
        if values:
            quality = values.get("calibration_quality") or "-"
            mean_error = values.get("reprojection_error_mean")
            max_error = values.get("reprojection_error_max")
        quality_status = "ok" if str(quality).lower() in {"excellent", "good"} else "warning" if str(quality).lower() in {"warning", "bad"} else "unknown"
        self.calibration_progress_cards["quality"].set_value(quality, status=quality_status)
        if mean_error is None and max_error is None:
            self.calibration_progress_cards["error"].set_value(None)
        else:
            try:
                error_text = f"{float(mean_error):.1f} / {float(max_error):.1f}"
            except (TypeError, ValueError):
                error_text = f"{mean_error or '-'} / {max_error or '-'}"
            self.calibration_progress_cards["error"].set_value(error_text)
    def calibration_label_display(self, label: str) -> str:
        return PITCH_POINT_DESCRIPTIONS_JA.get(str(label), str(label))

    def calibration_label_short(self, label: str) -> str:
        display = self.calibration_label_display(label)
        replacements = {
            "ペナルティエリア": "PA",
            "ゴールエリア": "GA",
            "コーナー": "角",
            "センター": "中",
        }
        for old, new in replacements.items():
            display = display.replace(old, new)
        return display[:14]

    def current_calibration_label(self) -> str:
        data = self.calibration_point_combo.currentData()
        if data:
            return str(data)
        text = self.calibration_point_combo.currentText().strip()
        for label, description in PITCH_POINT_DESCRIPTIONS_JA.items():
            if text == description:
                return label
        return text

    def calibration_point_labels(self) -> list[str]:
        labels = []
        for index in range(self.calibration_points_list.count()):
            item = self.calibration_points_list.item(index)
            labels.append(str(item.data(Qt.ItemDataRole.UserRole) or item.text()))
        return labels


    def update_calibration_guide(self) -> None:
        if not hasattr(self, "calibration_pitch_guide"):
            return
        selected = self.current_calibration_label() if hasattr(self, "calibration_point_combo") else ""
        labels = self.calibration_point_labels()
        selected_number = labels.index(selected) + 1 if selected in labels else len(self.gui_calibration_points) + 1
        if selected:
            selected_text = self.numbered_calibration_label(selected_number, selected)
        else:
            selected_text = "-"
        self.calibration_selected_point_label.setText(f"次にクリック: {selected_text}\nkey: {selected or '-'}")
        clicked_labels = [str(point.get("label", "")) for point in self.gui_calibration_points]
        self.calibration_pitch_guide.set_state(selected, clicked_labels, labels)
        self._update_calibration_progress_cards()
        self.update_calibration_point_overlay()


    def update_calibration_point_overlay(self) -> None:
        if hasattr(self, "calibration_clicked_points_list"):
            self.calibration_clicked_points_list.clear()
            for index, point in enumerate(self.gui_calibration_points, start=1):
                label = str(point.get("label", ""))
                image_point = point.get("image_point", [0, 0])
                try:
                    x = float(image_point[0])
                    y = float(image_point[1])
                except (TypeError, ValueError, IndexError):
                    x = 0.0
                    y = 0.0
                self.calibration_clicked_points_list.addItem(
                    f"{self.numbered_calibration_label(index, label)} ({x:.1f}, {y:.1f})"
                )
        if hasattr(self, "calibration_video_preview"):
            overlay_points = []
            for index, point in enumerate(self.gui_calibration_points, start=1):
                image_point = point.get("image_point", [0, 0])
                overlay_points.append(
                    {
                        "index": index,
                        "label": self.calibration_label_short(str(point.get("label", ""))),
                        "x": image_point[0],
                        "y": image_point[1],
                    }
                )
            self.calibration_video_preview.set_overlay_points(overlay_points)

    def add_calibration_image_point(self, x: int, y: int) -> None:
        label = self.current_calibration_label()
        if not label:
            self.warn("先に基準点名を選択してください。")
            return
        self.gui_calibration_points.append({"label": label, "image_point": [float(x), float(y)]})
        self.append_log(f"[INFO] calibration point {len(self.gui_calibration_points)}: {label} = ({x}, {y})")
        order = self.calibration_point_labels()
        next_index = len(self.gui_calibration_points)
        if next_index < len(order):
            combo_index = self.calibration_point_combo.findData(order[next_index])
            if combo_index >= 0:
                self.calibration_point_combo.setCurrentIndex(combo_index)
        self.update_calibration_guide()


    def update_calibration_quality_feedback(self, values: dict) -> None:
        quality = str(values.get("calibration_quality") or "").lower()
        mean_error = values.get("reprojection_error_mean")
        max_error = values.get("reprojection_error_max")
        self._update_calibration_progress_cards(values)
        if quality in {"bad", "warning"}:
            self.calibration_quality_warning_label.setText(
                "警告: calibration quality が低めです。点数を増やし、画面全体に散らしてクリックしてください。"
            )
        elif quality:
            self.calibration_quality_warning_label.setText(
                f"Quality: {quality} / mean: {mean_error or '-'} px / max: {max_error or '-'} px"
            )
        else:
            self.calibration_quality_warning_label.setText("")

    def add_calibration_point_label(self) -> None:
        label = self.current_calibration_label()
        if label:
            index = self.calibration_points_list.count() + 1
            item = QListWidgetItem(self.numbered_calibration_label(index, label))
            item.setData(Qt.ItemDataRole.UserRole, label)
            self.calibration_points_list.addItem(item)
        self.update_calibration_guide()

    def undo_calibration_point_label(self) -> None:
        if self.gui_calibration_points:
            self.gui_calibration_points.pop()
            self.update_calibration_guide()
            return
        count = self.calibration_points_list.count()
        if count > 0:
            self.calibration_points_list.takeItem(count - 1)
        self.update_calibration_guide()

    def clear_calibration_point_labels(self) -> None:
        if self.gui_calibration_points:
            self.gui_calibration_points.clear()
        else:
            self.calibration_points_list.clear()
        self.update_calibration_guide()

    def run_tracking(self) -> None:
        if not self.require_project():
            return
        preset_name = self.tracking_preset_combo.currentText().strip()
        command = python_script_command(
            self.python_executable,
            "run_tracker.py",
            "--project",
            str(self.current_project_dir),
            "--model",
            self.model_combo.currentText().strip() or "yolov8n.pt",
            "--device",
            self.device_combo.currentText(),
            "--target-team",
            self.target_team_combo.currentText(),
            "--min-target-score",
            f"{self.min_target_score_spin.value():.2f}",
            "--start-frame",
            str(self.start_frame_spin.value()),
        )
        if preset_name:
            command.extend(["--preset", preset_name])
        else:
            command.extend([
                "--tracker",
                self.tracker_combo.currentText().strip() or "bytetrack.yaml",
                "--imgsz",
                str(self.imgsz_spin.value()),
                "--conf",
                f"{self.conf_spin.value():.2f}",
                "--iou",
                f"{self.iou_spin.value():.2f}",
            ])
        if self.max_pixel_jump_spin.value() > 0:
            command.extend(["--max-pixel-jump", str(self.max_pixel_jump_spin.value())])
        if not self.referee_filter_check.isChecked():
            command.append("--disable-referee-filter")
        if not self.team_filter_check.isChecked():
            command.append("--disable-team-filter")
        if not preset_name:
            if self.strict_target_lock_check.isChecked():
                command.append("--strict-target-lock")
            else:
                command.append("--no-strict-target-lock")
            if not self.debug_frames_check.isChecked():
                command.append("--disable-debug-frames")
        if self.max_frames_spin.value() > 0:
            command.extend(["--max-frames", str(self.max_frames_spin.value())])
        run_name = self.current_tracking_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_calibration(self) -> None:
        if not self.require_project():
            return
        if self.gui_calibration_points:
            self.save_gui_calibration()
            return
        command = python_script_command(
            self.python_executable,
            "calibrate_pitch.py",
            "--project",
            str(self.current_project_dir),
            "--frame",
            str(self.calibration_frame_spin.value()),
        )
        labels = self.calibration_point_labels()
        if labels:
            command.extend(["--preset-points", ",".join(labels)])
        self.run_command(command, on_success=self.reload_current_project)

    def save_gui_calibration(self) -> None:
        if not self.require_project() or self.current_project is None or self.current_project_dir is None:
            return
        if len(self.gui_calibration_points) < 4:
            self.warn("キャリブレーションには最低4点が必要です。8点以上を推奨します。")
            return
        video_path = resolve_project_path(self.current_project_dir, self.current_project.get("video_path"))
        if video_path is None or not video_path.exists():
            self.warn("project.json の video_path が見つかりません。")
            return
        paths = get_project_paths(self.current_project_dir)
        paths["cache_dir"].mkdir(parents=True, exist_ok=True)
        paths["outputs_dir"].mkdir(parents=True, exist_ok=True)

        pitch = self.current_project.get("pitch", {}) if isinstance(self.current_project.get("pitch"), dict) else {}
        pitch_width_m = float(pitch.get("pitch_width_m") or self.current_project.get("pitch_width_m") or 105.0)
        pitch_height_m = float(pitch.get("pitch_height_m") or self.current_project.get("pitch_height_m") or 68.0)
        labels = [str(point["label"]) for point in self.gui_calibration_points]
        image_points = [list(point["image_point"]) for point in self.gui_calibration_points]
        try:
            calibration = create_calibration_from_points(
                video_path=video_path,
                output_path=paths["pitch_config_json"],
                frame_index=self.calibration_frame_spin.value(),
                pitch_width_m=pitch_width_m,
                pitch_height_m=pitch_height_m,
                image_points=image_points,
                point_labels=labels,
                overlay_path=paths["pitch_calibration_overlay_png"],
                warp_preview_path=paths["pitch_warp_preview_png"],
            )
        except Exception as exc:
            self.append_log(f"[ERROR] GUIキャリブレーションに失敗しました: {exc}")
            self.warn(f"キャリブレーションに失敗しました: {exc}")
            return

        pitch_data = {
            "config_path": path_for_project_json(self.current_project_dir, paths["pitch_config_json"]),
            "pitch_width_m": calibration.pitch_width_m,
            "pitch_height_m": calibration.pitch_height_m,
            "coordinate_direction": calibration.coordinate_direction,
            "pitch_orientation": calibration.pitch_orientation,
            "left_goal_label": calibration.left_goal_label,
            "right_goal_label": calibration.right_goal_label,
            "calibration_frame_index": calibration.calibration_frame_index,
            "image_points": calibration.image_points,
            "world_points": calibration.world_points,
            "point_labels": calibration.point_labels,
            "reprojection_error_mean": calibration.reprojection_error_mean,
            "reprojection_error_max": calibration.reprojection_error_max,
            "calibration_quality": calibration.calibration_quality,
            "used_ransac": calibration.used_ransac,
            "inlier_count": calibration.inlier_count,
            "outlier_count": calibration.outlier_count,
            "overlay_path": path_for_project_json(self.current_project_dir, paths["pitch_calibration_overlay_png"]),
            "warp_preview_path": path_for_project_json(self.current_project_dir, paths["pitch_warp_preview_png"]),
        }
        self.current_project["pitch"] = self.current_project.get("pitch", {})
        self.current_project["pitch"].update(pitch_data)
        self.current_project["pitch_width_m"] = calibration.pitch_width_m
        self.current_project["pitch_height_m"] = calibration.pitch_height_m
        self.current_project["coordinate_direction"] = calibration.coordinate_direction
        self.current_project["pitch_orientation"] = calibration.pitch_orientation
        self.current_project["left_goal_label"] = calibration.left_goal_label
        self.current_project["right_goal_label"] = calibration.right_goal_label
        self.current_project["cache_paths"] = self.current_project.get("cache_paths", {})
        self.current_project["cache_paths"].update(
            {"pitch_config_json": path_for_project_json(self.current_project_dir, paths["pitch_config_json"])}
        )
        self.current_project["output_paths"] = self.current_project.get("output_paths", {})
        self.current_project["output_paths"].update(
            {
                "pitch_calibration_overlay_png": path_for_project_json(
                    self.current_project_dir, paths["pitch_calibration_overlay_png"]
                ),
                "pitch_warp_preview_png": path_for_project_json(self.current_project_dir, paths["pitch_warp_preview_png"]),
            }
        )
        save_project(self.current_project_dir, self.current_project)
        self.append_log(
            "[INFO] GUIキャリブレーションを保存しました: "
            f"quality={calibration.calibration_quality}, "
            f"mean={calibration.reprojection_error_mean:.2f}px, "
            f"max={calibration.reprojection_error_max:.2f}px"
        )
        self.reload_current_project()

    def run_analysis(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "analyze_track.py",
            "--project",
            str(self.current_project_dir),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_comparison(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "compare_tracks.py",
            "--project",
            str(self.current_project_dir),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_analysis_report(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "generate_analysis_report.py",
            "--project",
            str(self.current_project_dir),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_generate_clips(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "generate_clips.py",
            "--project",
            str(self.current_project_dir),
            "--pre-sec",
            f"{self.clip_pre_sec_spin.value():.1f}",
            "--post-sec",
            f"{self.clip_post_sec_spin.value():.1f}",
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_interpolation(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "interpolate_lost.py",
            "--project",
            str(self.current_project_dir),
            "--max-gap-frames",
            str(self.interpolation_max_gap_spin.value()),
            "--smooth-window",
            str(self.interpolation_smooth_window_spin.value()),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)


    def run_match_analysis(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "analyze_match.py",
            "--project",
            str(self.current_project_dir),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_ball_annotation(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "annotate_ball.py",
            "--project",
            str(self.current_project_dir),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_ball_track_generation(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "detect_ball.py",
            "--project",
            str(self.current_project_dir),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_match_validation(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "validate_match_analysis.py",
            "--project",
            str(self.current_project_dir),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_standardize_players(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "standardize_all_tracks.py",
            "--project",
            str(self.current_project_dir),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_tracking_evaluation(self) -> None:
        if not self.require_project():
            return
        command = python_script_command(
            self.python_executable,
            "evaluate_tracking.py",
            "--project",
            str(self.current_project_dir),
        )
        run_name = self.current_analysis_run_name()
        if run_name:
            command.extend(["--run-name", run_name])
        self.run_command(command, on_success=self.reload_current_project)

    def run_environment_check(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.warn("別の処理が実行中です。完了してから再実行してください。")
            return
        self.environment_stdout_buffer = ""
        self.environment_stderr_buffer = ""
        self.environment_output.setPlainText("環境診断を実行中です...")
        command = python_script_command(self.python_executable, "-c", self.environment_check_code())
        self.set_running(True)
        self.worker = CommandWorker(command, cwd=self.project_root)
        self.worker.command_started.connect(self.on_command_started)
        self.worker.stdout_received.connect(self.on_environment_stdout)
        self.worker.stderr_received.connect(self.on_environment_stderr)
        self.worker.command_failed.connect(lambda text: self.append_log("[ERROR] " + text))
        self.worker.command_finished.connect(self.on_environment_finished)
        self.worker.start()

    def on_environment_stdout(self, text: str) -> None:
        self.environment_stdout_buffer += text
        self.append_log(text.rstrip())

    def on_environment_stderr(self, text: str) -> None:
        self.environment_stderr_buffer += text
        self.append_log("[stderr]\n" + text.rstrip())

    def on_environment_finished(self, exit_code: int) -> None:
        if exit_code == 0:
            data = self.parse_environment_json(self.environment_stdout_buffer)
            self.environment_report_text = self.format_environment_report(data)
            self.environment_output.setPlainText(self.environment_report_text)
            self.update_environment_panel(data)
            self.append_log(f"[INFO] 環境診断が完了しました。exit_code={exit_code}")
        else:
            report = "環境診断に失敗しました。\n\n"
            report += self.environment_stdout_buffer
            if self.environment_stderr_buffer:
                report += "\n[stderr]\n" + self.environment_stderr_buffer
            self.environment_report_text = report.strip()
            self.environment_output.setPlainText(self.environment_report_text)
            self.append_log(f"[ERROR] 環境診断が失敗しました。exit_code={exit_code}")
        self.worker = None
        self.set_running(False)

    def copy_environment_report(self) -> None:
        text = self.environment_report_text or self.environment_output.toPlainText()
        if not text.strip():
            self.warn("コピーできる診断結果がありません。先に環境診断を実行してください。")
            return
        QApplication.clipboard().setText(text)
        self.append_log("[INFO] 診断結果をクリップボードにコピーしました。")

    def save_environment_report(self) -> None:
        text = self.environment_report_text or self.environment_output.toPlainText()
        if not text.strip():
            self.warn("保存できる診断結果がありません。先に環境診断を実行してください。")
            return
        log_dir = self.project_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        output_path = log_dir / "environment_check.txt"
        output_path.write_text(text, encoding="utf-8")
        self.append_log(f"[INFO] 診断結果を保存しました: {output_path}")

    def parse_environment_json(self, text: str) -> dict:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            self.append_log("[ERROR] 環境診断のJSONを読み取れませんでした。")
            return {"raw_output": text, "errors": ["診断結果JSONを読み取れませんでした。"]}
        try:
            return json.loads(text[start : end + 1])
        except Exception as exc:
            self.append_log(f"[ERROR] 環境診断JSONの解析に失敗しました: {exc}")
            return {"raw_output": text, "errors": [f"診断結果JSONの解析に失敗しました: {exc}"]}

    def update_environment_panel(self, data: dict) -> None:
        requirements = data.get("requirements", {})
        requirement_lines = []
        for name, item in requirements.items():
            status = "OK" if item.get("installed") else "NG"
            requirement_lines.append(f"{name}: {status} ({item.get('version', '-')})")
        self.environment_panel.set_values(
            {
                "python": data.get("python"),
                "python_version": data.get("python_version"),
                "torch_version": data.get("torch", {}).get("version"),
                "cuda_available": data.get("torch", {}).get("cuda_available"),
                "gpu_name": data.get("torch", {}).get("gpu_name"),
                "ultralytics_version": data.get("ultralytics", {}).get("version"),
                "opencv_version": data.get("opencv", {}).get("version"),
                "project_root": data.get("project_root"),
                "venv_exists": "あり" if data.get("venv_exists") else "なし",
                "requirements": "\n".join(requirement_lines),
            }
        )
        cuda_available = bool(data.get("torch", {}).get("cuda_available"))
        self.environment_cards["python"].set_value(Path(str(data.get("python", "-"))).name)
        self.environment_cards["cuda_available"].set_value(
            "Available" if cuda_available else "Unavailable",
            status="ok" if cuda_available else "warning",
        )
        self.environment_cards["gpu_name"].set_value(data.get("torch", {}).get("gpu_name") or "-")
        self.environment_cards["venv_exists"].set_value(
            "あり" if data.get("venv_exists") else "なし",
            status="ok" if data.get("venv_exists") else "warning",
        )

    def format_environment_report(self, data: dict) -> str:
        torch_info = data.get("torch", {})
        ultralytics_info = data.get("ultralytics", {})
        opencv_info = data.get("opencv", {})
        requirements = data.get("requirements", {})
        lines = [
            "環境診断結果",
            "",
            f"使用Python: {data.get('python', '-')}",
            f"Python version: {data.get('python_version', '-')}",
            f"プロジェクトルート: {data.get('project_root', '-')}",
            f".venv存在確認: {'あり' if data.get('venv_exists') else 'なし'}",
            "",
            f"torch version: {torch_info.get('version', '-')}",
            f"CUDA available: {torch_info.get('cuda_available', '-')}",
            f"GPU name: {torch_info.get('gpu_name', '-')}",
            f"ultralytics version: {ultralytics_info.get('version', '-')}",
            f"opencv version: {opencv_info.get('version', '-')}",
            "",
            "requirements主要ライブラリ確認:",
        ]
        for name, item in requirements.items():
            status = "OK" if item.get("installed") else "NG"
            lines.append(f"- {name}: {status} ({item.get('version', '-')})")
            if item.get("error"):
                lines.append(f"  error: {item.get('error')}")
        errors = data.get("errors") or []
        if errors:
            lines.extend(["", "エラー/警告:"])
            lines.extend(f"- {error}" for error in errors)
        if data.get("raw_output"):
            lines.extend(["", "raw output:", str(data.get("raw_output"))])
        return "\n".join(lines)

    def environment_check_code(self) -> str:
        return r'''
import json
import os
import sys
from pathlib import Path
from importlib import metadata

def package_version(package_name):
    try:
        return metadata.version(package_name)
    except Exception as exc:
        return None, str(exc)

def requirement_status(package_name, import_name=None):
    import_name = import_name or package_name
    item = {"installed": False, "version": "未インストール", "error": ""}
    try:
        __import__(import_name)
        version = metadata.version(package_name)
        item.update({"installed": True, "version": version})
    except Exception as exc:
        item["error"] = str(exc)
    return item

data = {
    "python": sys.executable,
    "python_version": sys.version.replace("\n", " "),
    "project_root": os.getcwd(),
    "venv_exists": (Path(os.getcwd()) / ".venv").exists(),
    "torch": {"version": "未インストール", "cuda_available": False, "gpu_name": "未検出", "error": ""},
    "ultralytics": {"version": "未インストール", "error": ""},
    "opencv": {"version": "未インストール", "error": ""},
    "requirements": {},
    "errors": [],
}

try:
    import torch
    cuda_available = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "未検出"
    data["torch"] = {
        "version": getattr(torch, "__version__", "不明"),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "error": "",
    }
except Exception as exc:
    data["torch"]["error"] = str(exc)

try:
    import ultralytics
    data["ultralytics"] = {
        "version": getattr(ultralytics, "__version__", metadata.version("ultralytics")),
        "error": "",
    }
except Exception as exc:
    data["ultralytics"]["error"] = str(exc)

try:
    import cv2
    data["opencv"] = {"version": getattr(cv2, "__version__", "不明"), "error": ""}
except Exception as exc:
    data["opencv"]["error"] = str(exc)

for package_name, import_name in [
    ("opencv-python", "cv2"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("ultralytics", "ultralytics"),
    ("PySide6", "PySide6"),
    ("torch", "torch"),
]:
    data["requirements"][package_name] = requirement_status(package_name, import_name)

print(json.dumps(data, ensure_ascii=False, indent=2))
'''

    def run_command(self, command: list[str], on_success: Callable[[], None] | None = None) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.warn("別の処理が実行中です。完了してから再実行してください。")
            return
        self.set_running(True)
        self.worker = CommandWorker(command, cwd=self.project_root)
        self.worker.command_started.connect(self.on_command_started)
        self.worker.stdout_received.connect(lambda text: self.append_log(text.rstrip()))
        self.worker.stderr_received.connect(lambda text: self.append_log("[stderr]\n" + text.rstrip()))
        self.worker.command_failed.connect(lambda text: self.append_log("[ERROR] " + text))
        self.worker.command_finished.connect(lambda code: self.on_command_finished(code, on_success))
        self.worker.start()

    def on_command_started(self, display: str) -> None:
        self.command_history.append(display)
        self.command_history_box.setPlainText("\n".join(self.command_history))
        self.append_log("\n> " + display)

    def on_command_finished(self, exit_code: int, on_success: Callable[[], None] | None) -> None:
        if exit_code == 0:
            self.append_log(f"[INFO] コマンドが完了しました。exit_code={exit_code}")
            if on_success is not None:
                on_success()
        else:
            self.append_log(f"[ERROR] コマンドが失敗しました。exit_code={exit_code}")
        self.worker = None
        self.set_running(False)
        self.refresh_state()

    def reload_current_project(self) -> None:
        if self.current_project_dir is not None:
            self.load_project_by_ref(self.current_project_dir)

    def reload_results(self) -> None:
        if self.current_project_dir is not None:
            self.load_project_by_ref(self.current_project_dir)
        else:
            self.refresh_state()

    def set_start_frame_from_preview(self, frame_index: int) -> None:
        self.start_frame_spin.setValue(int(frame_index))
        self.append_log(f"[INFO] start-frame を {frame_index} に設定しました。")

    def set_calibration_frame_from_preview(self, frame_index: int) -> None:
        self.calibration_frame_spin.setValue(int(frame_index))
        self.append_log(f"[INFO] calibration frame を {frame_index} に設定しました。")

    def require_project(self) -> bool:
        if self.current_project_dir is None:
            self.warn("先にプロジェクトを作成または開いてください。")
            return False
        return True

    def refresh_state(self) -> None:
        project = self.current_project or {}
        project_dir = self.current_project_dir
        tracking_paths = (
            get_project_paths(project_dir, self.current_tracking_run_name()) if project_dir is not None else None
        )
        analysis_paths = (
            get_project_paths(project_dir, self.current_analysis_run_name()) if project_dir is not None else None
        )
        results_paths = (
            get_project_paths(project_dir, self.current_results_run_name()) if project_dir is not None else None
        )
        paths = tracking_paths

        if project:
            frame_size = f"{project.get('frame_width', '-')} x {project.get('frame_height', '-')}"
            video_name = Path(str(project.get("video_path") or "")).name
            is_8k = int(project.get("frame_width") or 0) >= 7000 or int(project.get("frame_height") or 0) >= 4000
            self.project_overview.set_values(
                {
                    "video_filename": video_name,
                    "fps": project.get("fps"),
                    "frame_size": frame_size,
                    "duration": self._format_project_duration(project),
                    "current_run": self.current_tracking_run_name() or "project root",
                    "8k_hint": "Use yolov8s+, imgsz 1920/2560, conf 0.05, botsort" if is_8k else "-",
                }
            )
            self.project_json_view.setPlainText(json.dumps(project, ensure_ascii=False, indent=2))
            project_name = str(project.get("project_name") or project_dir)
            self.tracking_project_label.setText(project_name)
            self.calibration_project_label.setText(project_name)
            self.analysis_project_label.setText(project_name)
            self.results_project_label.setText(project_name)
            if project.get("model"):
                self.model_combo.setCurrentText(str(project.get("model")))
            if str(project.get("device")) in ["cpu", "cuda"]:
                self.device_combo.setCurrentText(str(project.get("device")))
            if project.get("tracker"):
                self.tracker_combo.setCurrentText(str(project.get("tracker")))
            if project.get("imgsz"):
                self.imgsz_spin.setValue(int(project.get("imgsz")))
            if project.get("conf") is not None:
                self.conf_spin.setValue(float(project.get("conf")))
            if project.get("iou") is not None:
                self.iou_spin.setValue(float(project.get("iou")))
            target_team = str(project.get("target_team") or project.get("target_player", {}).get("target_team") or "team_a")
            if target_team in ["team_a", "team_b"]:
                self.target_team_combo.setCurrentText(target_team)
            if project.get("max_pixel_jump") is not None:
                self.max_pixel_jump_spin.setValue(int(float(project.get("max_pixel_jump") or 0)))
            if project.get("min_target_score") is not None:
                self.min_target_score_spin.setValue(float(project.get("min_target_score")))
            self.referee_filter_check.setChecked(bool(project.get("referee_filter_enabled", True)))
            self.team_filter_check.setChecked(bool(project.get("team_filter_enabled", True)))
            self.strict_target_lock_check.setChecked(bool(project.get("strict_target_lock", False)))
            self.debug_frames_check.setChecked(bool(project.get("debug_frames_enabled", True)))
            interpolation = project.get("interpolation", {}) if isinstance(project.get("interpolation"), dict) else {}
            if interpolation.get("max_gap_frames"):
                self.interpolation_max_gap_spin.setValue(int(interpolation.get("max_gap_frames")))
            if interpolation.get("smooth_window"):
                self.interpolation_smooth_window_spin.setValue(int(interpolation.get("smooth_window")))
            start_frame = project.get("target_player", {}).get("start_frame")
            if isinstance(start_frame, int):
                self.start_frame_spin.setValue(start_frame)
        else:
            self.project_overview.set_values({})
            self.project_json_view.clear()
            self.tracking_project_label.setText("プロジェクト未選択")
            self.calibration_project_label.setText("プロジェクト未選択")
            self.analysis_project_label.setText("プロジェクト未選択")
            self.results_project_label.setText("プロジェクト未選択")

        self.refresh_video_preview(project, project_dir)

        result_exists = tracking_paths["result_video"].exists() if tracking_paths else False
        tracks_exists = tracking_paths["tracks_raw_csv"].exists() if tracking_paths else False
        all_tracks_exists = tracking_paths["all_tracks_csv"].exists() if tracking_paths else False
        interpolated_exists = analysis_paths["tracks_interpolated_csv"].exists() if analysis_paths else False
        lost_exists = tracking_paths["lost_frames_csv"].exists() if tracking_paths else False
        target_profile_exists = tracking_paths["target_profile_json"].exists() if tracking_paths else False
        pitch_exists = tracking_paths["pitch_config_json"].exists() if tracking_paths else False
        self.pitch_config_status.set_status(pitch_exists, "あり" if pitch_exists else "なし")
        self.interpolation_status.set_status(interpolated_exists, "あり" if interpolated_exists else "なし")
        self.clips_status.set_status(
            analysis_paths["clips_manifest_json"].exists() if analysis_paths else False,
            "あり" if analysis_paths and analysis_paths["clips_manifest_json"].exists() else "なし",
        )
        pitch_config = (
            self._read_json_safely(tracking_paths["pitch_config_json"], "pitch_config.json", missing_ok=True)
            if tracking_paths
            else {}
        )
        pitch_project = project.get("pitch", {}) if isinstance(project.get("pitch"), dict) else {}
        calibration_quality_values = {
            "calibration_quality": pitch_config.get("calibration_quality") or pitch_project.get("calibration_quality"),
            "reprojection_error_mean": pitch_config.get("reprojection_error_mean")
            or pitch_project.get("reprojection_error_mean"),
            "reprojection_error_max": pitch_config.get("reprojection_error_max")
            or pitch_project.get("reprojection_error_max"),
            "inlier_count": pitch_config.get("inlier_count") or pitch_project.get("inlier_count"),
            "outlier_count": pitch_config.get("outlier_count") or pitch_project.get("outlier_count"),
        }
        self.calibration_quality_panel.set_values(calibration_quality_values)
        self.update_calibration_quality_feedback(calibration_quality_values)
        self._update_calibration_progress_cards(calibration_quality_values)
        self.load_calibration_points_from_config(pitch_config or pitch_project)
        project_runs = project.get("runs", {}) if isinstance(project.get("runs"), dict) else {}
        selected_run = (
            project_runs.get(self.current_tracking_run_name(), {})
            if self.current_tracking_run_name()
            else {}
        )
        tracking = (
            selected_run.get("tracking", {})
            if isinstance(selected_run.get("tracking"), dict)
            else project.get("tracking", {})
        )
        target_player = (
            selected_run.get("target_player", {})
            if isinstance(selected_run.get("target_player"), dict)
            else project.get("target_player", {})
        )
        self.tracking_status.set_values(
            {
                "result_exists": "あり" if result_exists else "なし",
                "tracks_exists": "あり" if tracks_exists else "なし",
                "all_tracks_exists": "あり" if all_tracks_exists else "なし",
                "lost_exists": "あり" if lost_exists else "なし",
                "target_profile_exists": "あり" if target_profile_exists else "なし",
                "target_team": project.get("target_team") or target_player.get("target_team"),
                "tracking_success_rate": tracking.get("tracking_success_rate"),
                "lost_frame_count": tracking.get("lost_frame_count"),
            }
        )
        self.refresh_summary(analysis_paths)
        self.update_analysis_pipeline_statuses(analysis_paths)
        self.refresh_results(results_paths)

    def refresh_video_preview(self, project: dict, project_dir: Path | None) -> None:
        video_path = None
        if project and project_dir is not None:
            try:
                video_path = resolve_project_path(project_dir, project.get("video_path"))
            except Exception as exc:
                self.append_log(f"[ERROR] video_pathを解決できませんでした: {exc}")
                video_path = None
        resolved_video_path = video_path.resolve() if video_path is not None else None
        if resolved_video_path == self.loaded_preview_video_path:
            return
        self.loaded_preview_video_path = resolved_video_path
        self.video_preview.load_video(resolved_video_path)
        if hasattr(self, "calibration_video_preview"):
            self.calibration_video_preview.load_video(resolved_video_path)

    def load_calibration_points_from_config(self, pitch_config: dict) -> None:
        if self.gui_calibration_points:
            self.update_calibration_guide()
            return
        image_points = pitch_config.get("image_points") if isinstance(pitch_config, dict) else None
        point_labels = pitch_config.get("point_labels") if isinstance(pitch_config, dict) else None
        if not image_points or not point_labels:
            self.update_calibration_guide()
            return
        restored = []
        for label, image_point in zip(point_labels, image_points):
            if not isinstance(image_point, (list, tuple)) or len(image_point) < 2:
                continue
            restored.append({"label": str(label), "image_point": [float(image_point[0]), float(image_point[1])]})
        self.gui_calibration_points = restored
        self.update_calibration_guide()

    def refresh_summary(self, paths: dict[str, Path] | None) -> None:
        summary = {}
        if paths and paths["summary_json"].exists():
            try:
                summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
            except Exception as exc:
                self.append_log(f"[ERROR] summary.jsonを読み込めませんでした: {exc}")
        elif self.current_project:
            summary = self.current_project.get("summary", {}) or {}
        self.summary_panel.set_values(summary)

        self.output_images_list.clear()
        if paths:
            for image_path in sorted(paths["outputs_dir"].glob("*.png")):
                self.output_images_list.addItem(str(image_path))

    def _is_live_qt_object(self, obj) -> bool:
        try:
            return obj is not None and is_qt_object_valid(obj)
        except RuntimeError:
            return False

    def _safe_set_card_value(self, cards: dict, key: str, value, status: str | None = None, subtitle: str | None = None) -> None:
        card = cards.get(key) if isinstance(cards, dict) else None
        if not self._is_live_qt_object(card):
            return
        try:
            if status is not None or subtitle is not None:
                card.set_value(value, status=status, subtitle=subtitle)
            else:
                card.set_value(value)
        except RuntimeError:
            return

    def _safe_reset_cards(self, cards: dict) -> None:
        if not isinstance(cards, dict):
            return
        for key in list(cards.keys()):
            self._safe_set_card_value(cards, key, None)

    def _safe_set_preview_image(self, previews: dict, key: str, path: Path | None) -> None:
        preview = previews.get(key) if isinstance(previews, dict) else None
        if not self._is_live_qt_object(preview):
            return
        try:
            preview.set_image(path)
        except RuntimeError:
            return

    def refresh_results(self, paths: dict[str, Path] | None) -> None:
        self.result_files_list.clear()
        self.runs_list.clear()
        self.clips_manifest_list.clear()
        if not paths:
            self.results_overview.set_values({})
            self._safe_reset_cards(self.result_cards)
            self._safe_reset_cards(self.comparison_cards)
            for key in list(self.result_image_previews.keys()):
                self._safe_set_preview_image(self.result_image_previews, key, None)
            return
        if self.current_project_dir is not None:
            runs = list_project_runs(self.current_project_dir)
            project_runs = self.current_project.get("runs", {}) if isinstance(self.current_project, dict) else {}
            for run_name in runs:
                run_info = project_runs.get(run_name, {}) if isinstance(project_runs, dict) else {}
                tracking = run_info.get("tracking", {}) if isinstance(run_info, dict) else {}
                success = tracking.get("tracking_success_rate")
                label = f"{run_name}"
                if success is not None:
                    label += f" | success={float(success):.3f}"
                self.runs_list.addItem(label)
            if not runs:
                self.runs_list.addItem("runsはまだありません。")
        project_json = self._read_json_safely(paths["project_json"], "project.json", missing_ok=False)
        if not project_json and self.current_project:
            project_json = self.current_project
        summary_json = self._read_json_safely(paths["summary_json"], "summary.json", missing_ok=True)
        if not summary_json and self.current_project:
            summary_json = self.current_project.get("summary", {}) or {}
        track_log_json = self._read_json_safely(paths["track_log_json"], "track_log.json", missing_ok=True)
        comparison_json = self._read_json_safely(
            paths["track_comparison_report_json"],
            "track_comparison_report.json",
            missing_ok=True,
        )
        clips_manifest_json = self._read_json_safely(
            paths["clips_manifest_json"],
            "clips_manifest.json",
            missing_ok=True,
        )
        analysis_report_json = self._read_json_safely(
            paths["analysis_report_json"],
            "analysis_report.json",
            missing_ok=True,
        )
        team_report_json = self._read_json_safely(
            paths["team_classification_report_json"],
            "team_classification_report.json",
            missing_ok=True,
        )
        role_report_json = self._read_json_safely(
            paths["role_classification_report_json"],
            "role_classification_report.json",
            missing_ok=True,
        )
        zone_statistics_json = self._read_json_safely(
            paths["zone_statistics_json"],
            "zone_statistics.json",
            missing_ok=True,
        )
        position_estimation_json = self._read_json_safely(
            paths["position_estimation_json"],
            "position_estimation.json",
            missing_ok=True,
        )
        sprint_report_json = self._read_json_safely(
            paths["sprint_report_json"],
            "sprint_report.json",
            missing_ok=True,
        )
        activity_report_json = self._read_json_safely(
            paths["activity_report_json"],
            "activity_report.json",
            missing_ok=True,
        )
        speed_profile_json = self._read_json_safely(
            paths["speed_profile_json"],
            "speed_profile.json",
            missing_ok=True,
        )
        position_stability_json = self._read_json_safely(
            paths["position_stability_json"],
            "position_stability.json",
            missing_ok=True,
        )
        match_analysis_report_json = self._read_json_safely(
            paths["match_analysis_report_json"],
            "match_analysis_report.json",
            missing_ok=True,
        )
        ball_interpolation_report_json = self._read_json_safely(
            paths["ball_interpolation_report_json"],
            "ball_interpolation_report.json",
            missing_ok=True,
        )
        players_tracks_report_json = self._read_json_safely(
            paths["players_tracks_report_json"],
            "players_tracks_report.json",
            missing_ok=True,
        )
        player_track_quality_report_json = self._read_json_safely(
            paths["player_track_quality_report_json"],
            "player_track_quality_report.json",
            missing_ok=True,
        )
        tracking_evaluation_report_json = self._read_json_safely(
            paths["tracking_evaluation_report_json"],
            "tracking_evaluation_report.json",
            missing_ok=True,
        )
        validation_report_json = self._read_json_safely(
            paths["validation_report_json"],
            "validation_report.json",
            missing_ok=True,
        )
        tracking_json = project_json.get("tracking", {}) if isinstance(project_json.get("tracking"), dict) else {}
        sam_summary = analysis_report_json.get("sam_summary", {}) if isinstance(analysis_report_json, dict) else {}
        team_summary = analysis_report_json.get("team_summary", {}) if isinstance(analysis_report_json, dict) else {}
        role_summary = analysis_report_json.get("role_summary", {}) if isinstance(analysis_report_json, dict) else {}
        if isinstance(analysis_report_json, dict):
            position_estimation_json = analysis_report_json.get("position_summary") or position_estimation_json
            zone_statistics_json = analysis_report_json.get("zone_summary") or zone_statistics_json
            sprint_report_json = analysis_report_json.get("sprint_summary") or sprint_report_json
            activity_report_json = analysis_report_json.get("activity_summary") or activity_report_json
        if not team_summary:
            team_summary = team_report_json
        if not role_summary:
            role_summary = role_report_json

        tracking_success_rate = self._pick_value(
            "tracking_success_rate",
            summary_json,
            track_log_json,
            tracking_json,
        )
        try:
            tracking_success_percent = float(tracking_success_rate) * 100.0 if tracking_success_rate is not None else None
        except (TypeError, ValueError):
            tracking_success_percent = tracking_success_rate
        validation_status = self._validation_status(validation_report_json)
        card_values = {
            "tracking_success_rate": tracking_success_percent,
            "validation_status": validation_status.get("label"),
            "position_confidence": position_estimation_json.get("confidence")
            or position_estimation_json.get("position_confidence"),
            "high_intensity_distance_m": activity_report_json.get("high_intensity_distance_m"),
            "stopped_time_sec": activity_report_json.get("stopped_time_sec"),
            "total_distance_m": summary_json.get("total_distance_m"),
            "max_speed_km_h": summary_json.get("max_speed_km_h") or activity_report_json.get("max_speed_km_h"),
            "average_speed_km_h": summary_json.get("average_speed_km_h") or activity_report_json.get("average_speed_km_h"),
            "lost_frame_count": self._pick_value("lost_frame_count", summary_json, track_log_json, tracking_json),
            "total_processed_frames": self._pick_value(
                "total_processed_frames",
                track_log_json,
                tracking_json,
                fallback_key="processed_frames",
            ),
            "estimated_position": summary_json.get("estimated_position") or position_estimation_json.get("estimated_position"),
            "sprint_count": summary_json.get("sprint_count") or sprint_report_json.get("sprint_count"),
            "team_a_count": team_summary.get("team_a_count"),
            "team_b_count": team_summary.get("team_b_count"),
            "team_unknown_count": team_summary.get("unknown_count"),
            "referee_count": role_summary.get("referee_count"),
            "role_unknown_count": role_summary.get("unknown_count"),
            "sam_usage_rate": sam_summary.get("sam_usage_rate"),
            "average_mask_quality_score": sam_summary.get("average_mask_quality_score"),
            "average_mask_person_ratio": sam_summary.get("average_mask_person_ratio"),
            "fatigue_index": summary_json.get("fatigue_index"),
            "position_stability": position_stability_json.get("role_stability") or summary_json.get("position_stability"),
            "direction_change_count": summary_json.get("direction_change_count"),
            "average_acceleration_m_s2": summary_json.get("average_acceleration_m_s2"),
            "peak_sprint_km_h": summary_json.get("peak_sprint_km_h") or speed_profile_json.get("max_speed_km_h"),
            "ball_detection_rate": (match_analysis_report_json.get("ball_detection") or {}).get("detection_rate"),
            "ball_coverage_rate": ball_interpolation_report_json.get("coverage_rate")
            or (match_analysis_report_json.get("ball_interpolation") or {}).get("coverage_rate"),
            "possession_unknown_rate": (match_analysis_report_json.get("possession") or {}).get("unknown_rate"),
            "pass_event_count": (match_analysis_report_json.get("passes") or {}).get("pass_event_count"),
            "pressing_intensity": (match_analysis_report_json.get("pressing") or {}).get("average_pressing_intensity"),
            "player_track_count": players_tracks_report_json.get("track_count")
            or (tracking_evaluation_report_json.get("summary") or {}).get("track_count"),
            "average_players_per_frame": (tracking_evaluation_report_json.get("summary") or {}).get("average_players_per_frame"),
            "bad_track_rate": player_track_quality_report_json.get("bad_rate")
            or ((match_analysis_report_json.get("player_tracks") or {}).get("quality") or {}).get("bad_rate"),
            "team_unknown_rate": players_tracks_report_json.get("team_unknown_rate"),
        }
        for key in list(self.result_cards.keys()):
            self._safe_set_card_value(self.result_cards, key, card_values.get(key))
        self._safe_set_card_value(
            self.result_cards,
            "validation_status",
            validation_status.get("label"),
            status=validation_status.get("status"),
            subtitle=validation_status.get("message"),
        )

        raw_comparison = comparison_json.get("tracks", {}).get("raw", {}) if comparison_json else {}
        interpolated_comparison = comparison_json.get("tracks", {}).get("interpolated", {}) if comparison_json else {}
        improvements = comparison_json.get("improvements", {}) if comparison_json else {}
        comparison_values = {
            "raw_total_frames": raw_comparison.get("total_frames"),
            "raw_lost_frame_count": raw_comparison.get("lost_frame_count"),
            "interpolated_lost_frame_count": interpolated_comparison.get("lost_frame_count"),
            "lost_reduction_interpolated": improvements.get("lost_reduction_interpolated"),
            "interpolated_frame_count": interpolated_comparison.get("interpolated_frame_count"),
            "raw_success_rate": raw_comparison.get("tracking_success_rate"),
            "interpolated_success_rate": interpolated_comparison.get("tracking_success_rate"),
            "raw_total_distance_m": raw_comparison.get("total_distance_m"),
            "interpolated_total_distance_m": interpolated_comparison.get("total_distance_m"),
            "interpolated_max_speed_km_h": interpolated_comparison.get("max_speed_km_h"),
            "interpolated_average_speed_km_h": interpolated_comparison.get("average_speed_km_h"),
            "interpolated_speed_outlier_count": interpolated_comparison.get("speed_outlier_count"),
            "interpolated_max_jump_distance": self._format_comparison_jump(interpolated_comparison),
        }
        for key in list(self.comparison_cards.keys()):
            self._safe_set_card_value(self.comparison_cards, key, comparison_values.get(key))

        self.results_overview.set_values(
            {
                "project_name": project_json.get("project_name"),
                "model": project_json.get("model"),
                "device": project_json.get("device"),
                "fps": project_json.get("fps"),
                "total_frames": project_json.get("total_frames"),
                "result_video": "あり" if paths["result_video"].exists() else "未生成",
                "summary_json": "あり" if paths["summary_json"].exists() else "未生成",
                "track_log_json": "あり" if paths["track_log_json"].exists() else "未生成",
                "track_comparison_report_json": "あり"
                if paths["track_comparison_report_json"].exists()
                else "未生成",
                "analysis_report_json": "あり" if paths["analysis_report_json"].exists() else "未生成",
                "validation_report_json": "あり" if paths["validation_report_json"].exists() else "未生成",
                "zone_statistics_json": "あり" if paths["zone_statistics_json"].exists() else "未生成",
                "position_estimation_json": "あり" if paths["position_estimation_json"].exists() else "未生成",
                "sprint_report_json": "あり" if paths["sprint_report_json"].exists() else "未生成",
                "activity_report_json": "あり" if paths["activity_report_json"].exists() else "未生成",
                "team_classification_report_json": "あり"
                if paths["team_classification_report_json"].exists()
                else "未生成",
                "role_classification_report_json": "あり"
                if paths["role_classification_report_json"].exists()
                else "未生成",
                "clips_manifest_json": "あり" if paths["clips_manifest_json"].exists() else "未生成",
                "ball_annotations_csv": "あり" if paths["ball_annotations_csv"].exists() else "未生成",
                "ball_autotrack_report_json": "あり" if paths["ball_autotrack_report_json"].exists() else "未生成",
                "ball_interpolation_report_json": "あり" if paths["ball_interpolation_report_json"].exists() else "未生成",
                "players_tracks_standardized_csv": "あり" if paths["players_tracks_standardized_csv"].exists() else "未生成",
                "player_track_quality_report_json": "あり" if paths["player_track_quality_report_json"].exists() else "未生成",
                "tracking_evaluation_report_json": "あり" if paths["tracking_evaluation_report_json"].exists() else "未生成",
                "pitch_calibration_overlay_png": "あり"
                if paths["pitch_calibration_overlay_png"].exists()
                else "未生成",
                "pitch_warp_preview_png": "あり" if paths["pitch_warp_preview_png"].exists() else "未生成",
            }
        )

        for key in list(self.result_image_previews.keys()):
            self._safe_set_preview_image(self.result_image_previews, key, paths.get(key))

        file_keys = [
            "tracks_raw_csv",
            "all_tracks_csv",
            "tracks_interpolated_csv",
            "tracks_corrected_csv",
            "lost_frames_csv",
            "interpolation_log_json",
            "track_log_json",
            "track_comparison_report_json",
            "analysis_report_json",
            "analysis_report_md",
            "validation_report_json",
            "validation_report_md",
            "zone_statistics_json",
            "position_estimation_json",
            "sprint_report_json",
            "activity_report_json",
            "movement_timeline_csv",
            "speed_profile_json",
            "movement_network_json",
            "position_stability_json",
            "zone_transition_json",
            "team_classification_report_json",
            "role_classification_report_json",
            "mask_analytics_csv",
            "clips_manifest_json",
            "target_profile_json",
            "pitch_config_json",
            "pitch_calibration_overlay_png",
            "pitch_warp_preview_png",
            "result_video",
            "clips_dir",
            "trajectory_png",
            "interpolated_trajectory_png",
            "track_comparison_png",
            "track_analyzed_csv",
            "pitch_trajectory_png",
            "heatmap_png",
            "heatmap_occupancy_png",
            "heatmap_movement_png",
            "speed_graph_png",
            "direction_map_png",
            "activity_timeline_png",
            "movement_network_png",
            "acceleration_graph_png",
            "zone_transition_png",
            "summary_json",
            "ball_tracks_csv",
            "ball_tracks_corrected_csv",
            "ball_annotations_csv",
            "ball_autotrack_report_json",
            "ball_interpolation_report_json",
            "players_tracks_standardized_csv",
            "players_tracks_report_json",
            "player_track_quality_csv",
            "player_track_quality_report_json",
            "tracking_evaluation_report_json",
            "tracking_evaluation_md",
            "match_analysis_evaluation_report_json",
            "match_analysis_evaluation_md",
            "event_alignment_csv",
            "event_alignment_report_json",
            "possession_timeline_csv",
            "pass_events_csv",
            "team_shape_timeline_csv",
            "pressing_timeline_csv",
            "offside_line_timeline_csv",
            "match_analysis_report_json",
            "match_analysis_report_md",
            "match_validation_report_json",
            "match_validation_report_md",
            "ball_trajectory_png",
            "possession_graph_png",
            "pass_network_png",
            "formation_map_png",
            "pressing_graph_png",
            "all_players_trajectory_png",
            "team_trajectories_png",
            "player_track_quality_png",
            "player_presence_timeline_png",
        ]
        for key in file_keys:
            path = paths[key]
            mark = "OK" if path.exists() else "--"
            self.result_files_list.addItem(f"[{mark}] {key}: {path}")

        for clip in clips_manifest_json.get("clips", []) if isinstance(clips_manifest_json, dict) else []:
            value = clip.get("value")
            unit = clip.get("value_unit") or ""
            value_text = f"{value} {unit}".strip()
            start_text = self._format_seconds_value(clip.get("start_time_sec"))
            end_text = self._format_seconds_value(clip.get("end_time_sec"))
            self.clips_manifest_list.addItem(
                f"{clip.get('event_type', '-')}: "
                f"{start_text} - {end_text} | "
                f"frame {clip.get('source_frame', '-')} | {value_text} | {clip.get('output_path', '-')}"
            )
        if paths["clips_manifest_json"].exists() and self.clips_manifest_list.count() == 0:
            self.clips_manifest_list.addItem("clips_manifest.json にクリップがありません。")

    def _read_json_safely(self, path: Path, label: str, missing_ok: bool) -> dict:
        if not path.exists():
            if not missing_ok:
                self.append_log(f"[ERROR] {label} が見つかりません: {path}")
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.append_log(f"[ERROR] {label} を読み込めませんでした: {exc}")
            return {}

    def _pick_value(self, key: str, *sources: dict, fallback_key: str | None = None):
        for source in sources:
            if not isinstance(source, dict):
                continue
            if source.get(key) is not None:
                return source.get(key)
            if fallback_key and source.get(fallback_key) is not None:
                return source.get(fallback_key)
        return None

    def _format_comparison_jump(self, summary: dict) -> str | None:
        value = summary.get("max_jump_distance") if isinstance(summary, dict) else None
        if value is None:
            return None
        unit = summary.get("max_jump_unit") or ""
        try:
            return f"{float(value):.2f} {unit}".strip()
        except (TypeError, ValueError):
            return f"{value} {unit}".strip()

    def _format_seconds_value(self, value) -> str:
        try:
            return f"{float(value):.2f}s"
        except (TypeError, ValueError):
            return "-s"

    def _validation_status(self, report: dict) -> dict[str, str]:
        if not report:
            return {"status": "unknown", "label": "未生成", "message": "validate_analysis.py 未実行"}
        raw_status = str(report.get("status") or report.get("overall_status") or "").lower()
        warnings = report.get("warnings") or report.get("warning_count") or []
        errors = report.get("errors") or report.get("error_count") or []
        if raw_status in {"error", "bad", "failed", "fail"} or (isinstance(errors, list) and errors):
            return {"status": "error", "label": "ERROR", "message": "要確認のエラーあり"}
        if raw_status in {"warning", "warn"} or (isinstance(warnings, list) and warnings):
            return {"status": "warning", "label": "WARNING", "message": "警告あり"}
        if raw_status in {"ok", "pass", "passed", "success"} or report:
            return {"status": "ok", "label": "OK", "message": "大きな異常なし"}
        return {"status": "unknown", "label": "UNKNOWN", "message": "状態不明"}

    def open_project_folder(self) -> None:
        if self.current_project_dir is None:
            self.warn("先にプロジェクトを作成または開いてください。")
            return
        self._open_path(self.current_project_dir)

    def open_outputs_folder(self) -> None:
        if self.current_project_dir is None:
            self.warn("先にプロジェクトを作成または開いてください。")
            return
        self._open_path(get_project_paths(self.current_project_dir, self.current_results_run_name())["outputs_dir"])

    def open_cache_folder(self) -> None:
        if self.current_project_dir is None:
            self.warn("先にプロジェクトを作成または開いてください。")
            return
        self._open_path(get_project_paths(self.current_project_dir, self.current_results_run_name())["cache_dir"])

    def open_clips_folder(self) -> None:
        if self.current_project_dir is None:
            self.warn("先にプロジェクトを作成または開いてください。")
            return
        clips_dir = get_project_paths(self.current_project_dir, self.current_results_run_name())["clips_dir"]
        clips_dir.mkdir(parents=True, exist_ok=True)
        self._open_path(clips_dir)

    def open_run_folder(self) -> None:
        if self.current_project_dir is None:
            self.warn("先にプロジェクトを作成または開いてください。")
            return
        run_name = self.current_results_run_name()
        if not run_name:
            self.warn("Results画面でrunを選択してください。")
            return
        run_dir = get_project_paths(self.current_project_dir, run_name)["run_dir"]
        if run_dir is None or not run_dir.exists():
            self.warn(f"runフォルダが見つかりません: {run_name}")
            return
        self._open_path(run_dir)

    def open_result_video(self) -> None:
        if self.current_project_dir is None:
            self.warn("先にプロジェクトを作成または開いてください。")
            return
        result_path = get_project_paths(self.current_project_dir, self.current_results_run_name())["result_video"]
        if not result_path.exists():
            self.warn("result.mp4 はまだ生成されていません。")
            return
        self._open_path(result_path)

    def _open_path(self, path: Path) -> None:
        if not path.exists():
            self.warn(f"パスが見つかりません: {path}")
            return
        try:
            os.startfile(str(path))
        except Exception as exc:
            self.append_log(f"[ERROR] パスを開けませんでした: {exc}")
            self.warn(f"パスを開けませんでした: {exc}")

    def set_running(self, running: bool) -> None:
        for button in [
            self.create_project_button,
            self.open_project_button,
            self.open_project_json_button,
            self.video_probe_button,
            self.run_tracking_button,
            self.run_calibration_button,
            self.add_calibration_point_button,
            self.undo_calibration_point_button,
            self.clear_calibration_points_button,
            self.run_interpolation_button,
            self.run_comparison_button,
            self.run_analysis_report_button,
            self.run_clips_button,
            self.run_analysis_button,
            self.run_ball_annotation_button,
            self.run_ball_track_button,
            self.run_standardize_players_button,
            self.run_tracking_evaluation_button,
            self.run_match_analysis_button,
            self.run_match_validation_button,
            self.environment_run_button,
        ]:
            button.setEnabled(not running)

    def append_log(self, text: str) -> None:
        if not text:
            return
        self.log_console.appendPlainText(text)
        cursor = self.log_console.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_console.setTextCursor(cursor)

    def toggle_log_console(self) -> None:
        visible = self.log_console.isVisible()
        self.log_console.setVisible(not visible)
        self.toggle_log_button.setText("ログを表示" if visible else "ログを隠す")

    def toggle_project_json_view(self) -> None:
        visible = self.project_json_view.isVisible()
        self.project_json_view.setVisible(not visible)
        self.project_json_toggle_button.setText("project.json を表示" if visible else "project.json を隠す")

    def warn(self, message: str) -> None:
        QMessageBox.warning(self, "確認してください", message)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(app_stylesheet())
