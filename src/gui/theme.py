from __future__ import annotations


BACKGROUND = "#111318"
PANEL = "#181b22"
PANEL_ALT = "#14171d"
BORDER = "#2a2f3a"
BORDER_SOFT = "#232833"
TEXT = "#e6edf3"
TEXT_MUTED = "#9aa4b2"
ACCENT = "#4d8dff"
ACCENT_HOVER = "#6aa2ff"
SUCCESS = "#3fb950"
WARNING = "#d29922"
DANGER = "#f85149"
FONT_SIZE_SM = 12
FONT_SIZE_MD = 13
FONT_SIZE_LG = 18
FONT_SIZE_XL = 26
SPACING_SM = 6
SPACING_MD = 10
SPACING_LG = 14


def app_stylesheet() -> str:
    return f"""
    QMainWindow, QWidget {{
        background: {BACKGROUND};
        color: {TEXT};
        font-size: {FONT_SIZE_MD}px;
    }}

    QSplitter::handle {{
        background: {BORDER_SOFT};
    }}

    QListWidget {{
        background: {PANEL_ALT};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 8px;
        outline: 0;
    }}
    QListWidget::item {{
        padding: 11px 13px;
        border-radius: 6px;
        color: {TEXT_MUTED};
    }}
    QListWidget::item:selected {{
        background: rgba(77, 141, 255, 0.18);
        color: #ffffff;
        border-left: 4px solid {ACCENT};
    }}

    QGroupBox {{
        background: {PANEL};
        border: 1px solid {BORDER};
        border-radius: 8px;
        margin-top: 18px;
        padding: 14px;
        font-weight: 700;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
        color: {TEXT};
    }}

    QFrame#summaryCard, QFrame#cardWidget, QFrame#metricCard {{
        background: {PANEL};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 12px;
    }}
    QLabel#summaryCardTitle, QLabel#sectionEyebrow {{
        color: {TEXT_MUTED};
        font-size: 12px;
        font-weight: 700;
    }}
    QLabel#summaryCardValue {{
        color: #f5f8ff;
        font-size: 22px;
        font-weight: 800;
    }}
    QLabel#sectionTitle {{
        color: {TEXT};
        font-size: {FONT_SIZE_LG}px;
        font-weight: 800;
    }}
    QLabel#metricTitle {{
        color: {TEXT_MUTED};
        font-size: {FONT_SIZE_SM}px;
        font-weight: 800;
    }}
    QLabel#metricValue {{
        color: #f5f8ff;
        font-size: {FONT_SIZE_XL}px;
        font-weight: 900;
    }}
    QLabel#metricSubtitle {{
        color: {TEXT_MUTED};
        font-size: {FONT_SIZE_SM}px;
    }}

    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{
        background: #0e1015;
        color: {TEXT};
        border: 1px solid {BORDER};
        border-radius: 6px;
        padding: 7px 9px;
        selection-background-color: {ACCENT};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {{
        border: 1px solid {ACCENT};
    }}

    QPushButton {{
        background: {ACCENT};
        color: #ffffff;
        border: 0;
        border-radius: 6px;
        padding: 8px 12px;
        font-weight: 700;
    }}
    QPushButton:hover {{
        background: {ACCENT_HOVER};
    }}
    QPushButton:pressed {{
        background: #3976db;
    }}
    QPushButton:disabled {{
        background: #303642;
        color: #7d8794;
    }}

    QCheckBox {{
        spacing: 8px;
        color: {TEXT};
    }}

    QLabel#statusLabel, QLabel#statusBadge {{
        border-radius: 10px;
        padding: 3px 8px;
        font-weight: 800;
    }}
    QLabel#statusLabel[state="ok"], QLabel#statusBadge[state="ok"] {{
        background: rgba(63, 185, 80, 0.15);
        color: {SUCCESS};
    }}
    QLabel#statusLabel[state="bad"], QLabel#statusBadge[state="bad"] {{
        background: rgba(248, 81, 73, 0.15);
        color: {DANGER};
    }}
    QLabel#statusLabel[state="neutral"], QLabel#statusBadge[state="neutral"] {{
        background: rgba(210, 153, 34, 0.15);
        color: {WARNING};
    }}

    QLabel#imagePreview, QLabel#videoPreview {{
        background: #0b0d12;
        border: 1px solid {BORDER};
        border-radius: 8px;
        color: {TEXT_MUTED};
        font-size: 15px;
    }}
    QFrame#pitchGuide {{
        background: #0b0d12;
        border: 1px solid {BORDER};
        border-radius: 8px;
    }}
    """
