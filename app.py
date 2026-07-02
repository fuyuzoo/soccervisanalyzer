from __future__ import annotations

import os
import sys
from pathlib import Path

from src.utils import configure_utf8_stdio


def main() -> int:
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"
    configure_utf8_stdio()
    try:
        from PySide6.QtWidgets import QApplication
    except ModuleNotFoundError:
        print("PySide6が見つかりません。PowerShellで pip install -r requirements.txt を実行してください。")
        return 1

    from src.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Soccer Player Tracker MVP")
    window = MainWindow(project_root=Path(__file__).resolve().parent)
    window.resize(1280, 820)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
