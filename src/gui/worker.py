from __future__ import annotations

import os
import subprocess
from pathlib import Path

from PySide6.QtCore import QThread, Signal


class CommandWorker(QThread):
    """CLIスクリプトをUIスレッド外で実行するワーカー。"""

    command_started = Signal(str)
    stdout_received = Signal(str)
    stderr_received = Signal(str)
    command_failed = Signal(str)
    command_finished = Signal(int)

    def __init__(self, command: list[str], cwd: str | Path) -> None:
        super().__init__()
        self.command = [str(part) for part in command]
        self.cwd = str(cwd)

    def run(self) -> None:
        display = subprocess.list2cmdline(self.command)
        self.command_started.emit(display)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        try:
            completed = subprocess.run(
                self.command,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
        except Exception as exc:
            self.command_failed.emit(f"コマンドを実行できませんでした: {exc}")
            self.command_finished.emit(-1)
            return

        if completed.stdout:
            self.stdout_received.emit(completed.stdout)
        if completed.stderr:
            self.stderr_received.emit(completed.stderr)
        self.command_finished.emit(int(completed.returncode))
