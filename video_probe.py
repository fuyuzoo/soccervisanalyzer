from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2

from src.project.project_io import ensure_project_dirs, load_project, resolve_project_path
from src.utils import AppError, configure_utf8_stdio, print_error, print_info, save_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Probe video metadata and recommend safe 8K test presets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="Video file path")
    group.add_argument("--project", help="projects/<name> or project.json")
    return parser


def fourcc_to_string(value: float) -> str:
    try:
        code = int(value)
        chars = [chr((code >> 8 * i) & 0xFF) for i in range(4)]
        text = "".join(chars).strip("\x00 ")
        return text or "unknown"
    except Exception:
        return "unknown"


def recommended_presets(width: int, height: int) -> list[str]:
    max_side = max(width, height)
    if max_side >= 7000 or height >= 4000:
        return ["quick_test_300", "quality_test_600", "high_quality_1200", "full_run_safe"]
    if max_side >= 3800:
        return ["quick_test_300", "quality_test_600", "full_run_safe"]
    return ["quick_test_300"]


def probe_video(video_path: str | Path) -> dict[str, Any]:
    path = Path(video_path)
    if not path.exists():
        raise AppError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise AppError(f"Could not open video: {path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        codec = fourcc_to_string(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    finally:
        cap.release()
    duration_sec = float(frame_count / fps) if fps > 0 else None
    size_gb = float(path.stat().st_size / (1024 ** 3)) if path.exists() else None
    is_4k = width >= 3840 or height >= 2160
    is_8k = width >= 7000 or height >= 4000
    warnings: list[str] = []
    if is_8k:
        warnings.append("8K/high-resolution footage: start with short runs and avoid full-length processing first.")
    elif is_4k:
        warnings.append("4K footage: use short test runs before full analysis.")
    if fps <= 0:
        warnings.append("FPS could not be read correctly.")
    return {
        "video_path": str(path),
        "resolution": f"{width}x{height}",
        "frame_width": width,
        "frame_height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration_sec": duration_sec,
        "codec": codec,
        "estimated_file_size_gb": size_gb,
        "is_4k_or_higher": bool(is_4k),
        "is_8k_or_higher": bool(is_8k),
        "recommended_presets": recommended_presets(width, height),
        "warnings": warnings,
    }


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        project_dir = None
        if args.project:
            project, project_dir = load_project(args.project)
            video_path = resolve_project_path(project_dir, project.get("video_path"))
            if video_path is None:
                raise AppError("project.json has no video_path.")
        else:
            video_path = Path(args.video)
        report = probe_video(video_path)
        if project_dir is not None:
            paths = ensure_project_dirs(project_dir)
            output_path = paths["outputs_dir"] / "video_probe_report.json"
            save_json(output_path, report)
            print_info(f"Saved: {output_path}")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
