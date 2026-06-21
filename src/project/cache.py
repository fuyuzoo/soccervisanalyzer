from __future__ import annotations

from pathlib import Path


def cache_file(project_dir: str | Path, name: str) -> Path:
    return Path(project_dir) / "cache" / name


def output_file(project_dir: str | Path, name: str) -> Path:
    return Path(project_dir) / "outputs" / name


def debug_file(project_dir: str | Path, name: str) -> Path:
    return Path(project_dir) / "debug" / name

