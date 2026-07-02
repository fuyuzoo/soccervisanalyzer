from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.match_analysis.common import read_csv_or_empty, write_csv, write_json
from src.project.project_io import ensure_project_dirs, load_project, resolve_project_path
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


WINDOW_NAME = "Ball Annotation"
CSV_COLUMNS = ["frame_index", "time_sec", "ball_x", "ball_y", "confidence", "source", "manual_required"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="動画フレーム上でボール位置を手動/半自動アノテーションします。")
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="run名")
    parser.add_argument("--start-frame", type=int, default=0, help="開始フレーム")
    parser.add_argument("--step", type=int, default=10, help="n/pで移動するフレーム数")
    parser.add_argument("--auto-track", action="store_true", help="auto-trackをONの状態で起動します。最初の手動点が必要です")
    parser.add_argument("--auto-step", type=int, default=1, help="auto-track時に何フレームずつ進むか")
    parser.add_argument("--max-auto-frames", type=int, default=300, help="auto-trackを一度に進める最大フレーム数")
    parser.add_argument("--template-size", type=int, default=32, help="ボール周辺テンプレートの一辺px")
    parser.add_argument("--search-radius", type=int, default=90, help="次フレーム探索範囲px")
    parser.add_argument("--min-confidence", type=float, default=0.55, help="manual_requiredにする信頼度しきい値")
    return parser


def _bool_value(value: Any) -> bool:
    return str(value).lower() in {"true", "1", "yes", "y"}


def load_annotations(path: Path) -> dict[int, dict[str, Any]]:
    df = read_csv_or_empty(path)
    annotations: dict[int, dict[str, Any]] = {}
    if df.empty:
        return annotations
    for row in df.itertuples(index=False):
        try:
            frame = int(getattr(row, "frame_index"))
            annotations[frame] = {
                "frame_index": frame,
                "time_sec": float(getattr(row, "time_sec", 0.0)),
                "ball_x": float(getattr(row, "ball_x")),
                "ball_y": float(getattr(row, "ball_y")),
                "confidence": float(getattr(row, "confidence", 1.0)),
                "source": str(getattr(row, "source", "manual") or "manual"),
                "manual_required": _bool_value(getattr(row, "manual_required", False)),
            }
        except Exception:
            continue
    return annotations


def save_annotations(path: Path, annotations: dict[int, dict[str, Any]], fps: float) -> None:
    rows = []
    for frame in sorted(annotations):
        item = annotations[frame].copy()
        item["frame_index"] = frame
        item["time_sec"] = frame / float(fps or 30.0)
        item["confidence"] = float(item.get("confidence", 1.0) or 1.0)
        item["source"] = str(item.get("source") or "manual")
        item["manual_required"] = bool(item.get("manual_required", False))
        rows.append(item)
    write_csv(path, pd.DataFrame(rows, columns=CSV_COLUMNS))


def make_report(annotations: dict[int, dict[str, Any]], fps: float, total_frames: int, settings: dict[str, Any]) -> dict[str, Any]:
    source_counts: dict[str, int] = {}
    manual_required_count = 0
    for item in annotations.values():
        source = str(item.get("source") or "unknown")
        source_counts[source] = source_counts.get(source, 0) + 1
        manual_required_count += 1 if item.get("manual_required") else 0
    return {
        "total_frames": int(total_frames),
        "annotation_count": int(len(annotations)),
        "manual_required_count": int(manual_required_count),
        "coverage_rate": float(len(annotations) / total_frames) if total_frames else 0.0,
        "fps": float(fps or 30.0),
        "source_counts": source_counts,
        "settings": settings,
        "notes": [
            "template_track/optical_flowは研究用の半自動候補です。",
            "manual_required=trueのフレームはクリック修正を推奨します。",
        ],
    }


def save_autotrack_report(path: Path, annotations: dict[int, dict[str, Any]], fps: float, total_frames: int, settings: dict[str, Any]) -> None:
    write_json(path, make_report(annotations, fps, total_frames, settings))


def crop_patch(gray: Any, center: tuple[float, float], size: int) -> Any | None:
    half = max(4, int(size // 2))
    x = int(round(center[0]))
    y = int(round(center[1]))
    h, w = gray.shape[:2]
    x1, x2 = max(0, x - half), min(w, x + half)
    y1, y2 = max(0, y - half), min(h, y + half)
    if x2 - x1 < half or y2 - y1 < half:
        return None
    return gray[y1:y2, x1:x2].copy()


def template_match_near(cv2: Any, gray: Any, template: Any, center: tuple[float, float], search_radius: int) -> tuple[float, float, float] | None:
    if template is None:
        return None
    th, tw = template.shape[:2]
    h, w = gray.shape[:2]
    cx, cy = int(round(center[0])), int(round(center[1]))
    radius = max(search_radius, max(tw, th))
    x1, x2 = max(0, cx - radius), min(w, cx + radius)
    y1, y2 = max(0, cy - radius), min(h, cy + radius)
    roi = gray[y1:y2, x1:x2]
    if roi.shape[0] < th or roi.shape[1] < tw:
        return None
    result = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    _, max_value, _, max_loc = cv2.minMaxLoc(result)
    return float(x1 + max_loc[0] + tw / 2.0), float(y1 + max_loc[1] + th / 2.0), float(max_value)


def optical_flow_point(cv2: Any, prev_gray: Any, gray: Any, center: tuple[float, float]) -> tuple[float, float, float] | None:
    try:
        import numpy as np
    except Exception:
        return None
    prev_pts = np.array([[[float(center[0]), float(center[1])]]], dtype=np.float32)
    next_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None)
    if next_pts is None or status is None or int(status[0][0]) != 1:
        return None
    error = float(err[0][0]) if err is not None else 50.0
    confidence = max(0.0, min(1.0, 1.0 - error / 60.0))
    return float(next_pts[0][0][0]), float(next_pts[0][0][1]), confidence


def annotate_item(frame_index: int, fps: float, x: float, y: float, confidence: float, source: str, manual_required: bool) -> dict[str, Any]:
    return {
        "frame_index": int(frame_index),
        "time_sec": int(frame_index) / float(fps or 30.0),
        "ball_x": float(x),
        "ball_y": float(y),
        "confidence": float(confidence),
        "source": source,
        "manual_required": bool(manual_required),
    }


def read_frame(cap: Any, cv2: Any, frame_index: int) -> tuple[bool, Any, Any]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    if not ok:
        return False, None, None
    return True, frame, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def init_auto_state(
    cv2: Any,
    cap: Any,
    annotations: dict[int, dict[str, Any]],
    frame_index: int,
    template_size: int,
    processed: int = 0,
) -> dict[str, Any] | None:
    if frame_index not in annotations:
        print_info("auto-track開始には、先にクリックでボール位置を1点登録してください。")
        return None
    ok, _frame, gray = read_frame(cap, cv2, frame_index)
    if not ok:
        return None
    item = annotations[frame_index]
    pos = (float(item["ball_x"]), float(item["ball_y"]))
    template = crop_patch(gray, pos, template_size)
    if template is None:
        print_info("テンプレートを作成できませんでした。ボールが画面端に近すぎる可能性があります。")
        return None
    return {
        "base_frame": int(frame_index),
        "last_frame": int(frame_index),
        "prev_gray": gray,
        "prev_pos": pos,
        "template": template,
        "processed": int(processed),
        "last_confidence": float(item.get("confidence", 1.0)),
        "last_manual_required": bool(item.get("manual_required", False)),
    }


def track_next_frame(
    cv2: Any,
    cap: Any,
    annotations: dict[int, dict[str, Any]],
    state: dict[str, Any],
    fps: float,
    total_frames: int,
    auto_step: int,
    max_auto_frames: int,
    template_size: int,
    search_radius: int,
    min_confidence: float,
) -> tuple[int, bool, dict[str, Any]]:
    current = int(state["last_frame"])
    target = current + max(1, int(auto_step))
    last_valid = max(0, total_frames - 1) if total_frames else target
    if target > last_valid or int(state["processed"]) >= max_auto_frames:
        return min(current, last_valid), False, state

    ok, _frame, gray = read_frame(cap, cv2, target)
    if not ok:
        return current, False, state

    prev_pos = state["prev_pos"]
    tm = template_match_near(cv2, gray, state.get("template"), prev_pos, search_radius)
    flow = optical_flow_point(cv2, state.get("prev_gray"), gray, prev_pos)
    chosen: tuple[float, float, float, str] | None = None
    if tm is not None:
        chosen = (tm[0], tm[1], tm[2], "template_track")
    if flow is not None and (chosen is None or flow[2] > chosen[2] + 0.08):
        chosen = (flow[0], flow[1], flow[2], "optical_flow")

    if chosen is None:
        x, y, confidence, source = float(prev_pos[0]), float(prev_pos[1]), 0.0, "template_track"
        manual_required = True
    else:
        x, y, confidence, source = chosen
        manual_required = confidence < min_confidence

    annotations[target] = annotate_item(target, fps, x, y, confidence, source, manual_required)
    state["last_frame"] = int(target)
    state["prev_gray"] = gray
    state["prev_pos"] = (float(x), float(y))
    state["processed"] = int(state["processed"]) + 1
    state["last_confidence"] = float(confidence)
    state["last_manual_required"] = bool(manual_required)
    if not manual_required:
        updated_template = crop_patch(gray, (x, y), template_size)
        if updated_template is not None:
            state["template"] = updated_template
    return int(target), not manual_required, state


def draw_annotation(cv2: Any, display: Any, item: dict[str, Any]) -> None:
    x = int(round(float(item["ball_x"])))
    y = int(round(float(item["ball_y"])))
    manual_required = bool(item.get("manual_required", False))
    color = (0, 80, 255) if manual_required else (0, 200, 255)
    label = f"BALL {item.get('source', 'manual')} {float(item.get('confidence', 0.0)):.2f}"
    if manual_required:
        label += " CHECK"
    cv2.circle(display, (x, y), 10, color, 2)
    cv2.circle(display, (x, y), 2, color, -1)
    cv2.putText(display, label, (x + 12, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)


def run_annotation(
    video_path: Path,
    output_csv: Path,
    report_json: Path,
    start_frame: int = 0,
    step: int = 10,
    auto_track: bool = False,
    auto_step: int = 1,
    max_auto_frames: int = 300,
    template_size: int = 32,
    search_radius: int = 90,
    min_confidence: float = 0.55,
) -> None:
    try:
        import cv2
    except Exception as exc:
        raise AppError(f"OpenCVを読み込めませんでした。requirements.txtを確認してください: {exc}") from exc

    if not video_path.exists():
        raise AppError(f"動画ファイルが見つかりません: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise AppError(f"動画を開けませんでした: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_index = max(0, min(int(start_frame), max(0, total_frames - 1))) if total_frames else max(0, int(start_frame))
    step = max(1, int(step or 1))
    auto_step = max(1, int(auto_step or 1))
    max_auto_frames = max(1, int(max_auto_frames or 1))
    annotations = load_annotations(output_csv)
    settings = {
        "auto_track": bool(auto_track),
        "auto_step": int(auto_step),
        "max_auto_frames": int(max_auto_frames),
        "template_size": int(template_size),
        "search_radius": int(search_radius),
        "min_confidence": float(min_confidence),
    }
    auto_enabled = bool(auto_track)
    auto_state: dict[str, Any] | None = None
    status_message = "auto-track ON" if auto_enabled else "auto-track OFF"

    def save_all() -> None:
        save_annotations(output_csv, annotations, fps)
        save_autotrack_report(report_json, annotations, fps, total_frames, settings)

    def set_ball(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        nonlocal auto_state, annotations, frame_index, status_message
        if event == cv2.EVENT_LBUTTONDOWN:
            annotations[frame_index] = annotate_item(frame_index, fps, x, y, 1.0, "manual", False)
            auto_state = init_auto_state(cv2, cap, annotations, frame_index, template_size) if auto_enabled else None
            status_message = "manual point set"

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, set_ball)

    while True:
        ok, frame, _gray = read_frame(cap, cv2, frame_index)
        if not ok:
            print_info("フレームを読み込めませんでした。終了します。")
            break

        display = frame.copy()
        current_item = annotations.get(frame_index)
        if current_item:
            draw_annotation(cv2, display, current_item)

        confidence = float(current_item.get("confidence", 0.0)) if current_item else 0.0
        manual_required = bool(current_item.get("manual_required", False)) if current_item else False
        manual_required_count = sum(1 for item in annotations.values() if item.get("manual_required"))
        progress_text = ""
        if auto_enabled and auto_state is not None:
            progress_text = f"  auto progress {auto_state.get('processed', 0)}/{max_auto_frames}"
        cv2.putText(display, f"frame {frame_index}/{max(0, total_frames - 1)}  time {frame_index / float(fps or 30.0):.2f}s", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (240, 240, 240), 2)
        cv2.putText(display, f"auto={'ON' if auto_enabled else 'OFF'} conf={confidence:.2f} manual_required={manual_required}{progress_text}", (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 220, 180), 2)
        cv2.putText(display, f"points={len(annotations)} check={manual_required_count} step={step} auto_step={auto_step}  {status_message}", (20, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2)
        cv2.putText(display, "click: fix | Space: approve | a: auto ON/OFF | n/p | c: clear | s: save | q/Esc: quit", (20, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 2)
        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(30 if auto_enabled else 0) & 0xFF
        if key in {ord("q"), 27}:
            save_all()
            print_info(f"保存して終了しました: {output_csv}")
            break
        if key == ord("s"):
            save_all()
            status_message = f"saved: {output_csv}"
        elif key == ord("a"):
            auto_enabled = not auto_enabled
            auto_state = init_auto_state(cv2, cap, annotations, frame_index, template_size) if auto_enabled else None
            status_message = "auto-track ON" if auto_enabled else "auto-track OFF"
        elif key == ord("n"):
            auto_enabled = False
            auto_state = None
            frame_index = min(frame_index + step, max(0, total_frames - 1)) if total_frames else frame_index + step
        elif key == ord("p"):
            auto_enabled = False
            auto_state = None
            frame_index = max(frame_index - step, 0)
        elif key == ord("c"):
            annotations.pop(frame_index, None)
            auto_state = None
            status_message = "cleared current frame"
        elif key == 32:
            if frame_index in annotations:
                annotations[frame_index]["manual_required"] = False
                annotations[frame_index]["confidence"] = max(float(annotations[frame_index].get("confidence", 0.0)), min_confidence)
                auto_state = init_auto_state(cv2, cap, annotations, frame_index, template_size) if auto_enabled else None
                status_message = "approved"

        if auto_enabled:
            if auto_state is None:
                auto_state = init_auto_state(cv2, cap, annotations, frame_index, template_size)
                if auto_state is None:
                    auto_enabled = False
                    status_message = "auto stopped: click ball first"
                    continue
            frame_index, keep_running, auto_state = track_next_frame(
                cv2,
                cap,
                annotations,
                auto_state,
                fps,
                total_frames,
                auto_step,
                max_auto_frames,
                template_size,
                search_radius,
                min_confidence,
            )
            if not keep_running:
                auto_enabled = False
                status_message = "auto stopped: low confidence or limit reached"

    cap.release()
    cv2.destroyAllWindows()


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        project, project_dir = load_project(args.project)
        paths = ensure_project_dirs(project_dir, args.run_name)
        video_path = resolve_project_path(project_dir, project.get("video_path"))
        if video_path is None:
            raise AppError("project.jsonにvideo_pathがありません。create_project.pyで動画を指定してください。")
        run_annotation(
            video_path,
            paths["ball_annotations_csv"],
            paths["ball_autotrack_report_json"],
            start_frame=args.start_frame,
            step=args.step,
            auto_track=args.auto_track,
            auto_step=args.auto_step,
            max_auto_frames=args.max_auto_frames,
            template_size=args.template_size,
            search_radius=args.search_radius,
            min_confidence=args.min_confidence,
        )
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"Ball Annotationに失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
