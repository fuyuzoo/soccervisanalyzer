from __future__ import annotations

from pathlib import Path


def python_script_command(python_executable: str | Path, script_name: str, *args: str | Path) -> list[str]:
    return [str(python_executable), script_name, *[str(arg) for arg in args]]
