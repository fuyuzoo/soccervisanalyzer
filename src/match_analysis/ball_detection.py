from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from .common import add_pitch_coordinates_from_homography, frame_time_index, read_csv_or_empty, write_csv, write_json
from .visualization import save_ball_trajectory


BALL_CLASS_NAMES = {"sports ball", "ball"}
LARGE_GAP_WARNING_FRAMES = 90
LARGE_JUMP_WARNING_PX = 650.0
LARGE_JUMP_PER_FRAME_PX = 35.0


def empty_ball_tracks(all_tracks: pd.DataFrame, fps: float = 30.0) -> pd.DataFrame:
    timeline = frame_time_index(all_tracks, fps=fps)
    return pd.DataFrame(
        {
            "frame_index": timeline.get("frame_index", pd.Series(dtype="int64")),
            "time_sec": timeline.get("time_sec", pd.Series(dtype="float64")),
            "ball_x": pd.NA,
            "ball_y": pd.NA,
            "ball_x_px": pd.NA,
            "ball_y_px": pd.NA,
            "ball_x_m": pd.NA,
            "ball_y_m": pd.NA,
            "coordinate_system": "image_px",
            "confidence": 0.0,
            "detected_flag": False,
            "interpolated_flag": False,
            "source": "not_detected",
        }
    )


def _timeline_for_ball(all_tracks: pd.DataFrame, fallback_frames: int = 0, fps: float = 30.0) -> pd.DataFrame:
    timeline = frame_time_index(all_tracks, fallback_frames=fallback_frames, fps=fps)
    if timeline.empty:
        return pd.DataFrame({"frame_index": pd.Series(dtype="int64"), "time_sec": pd.Series(dtype="float64")})
    timeline = timeline.copy()
    timeline["frame_index"] = pd.to_numeric(timeline["frame_index"], errors="coerce").fillna(0).astype(int)
    timeline["time_sec"] = pd.to_numeric(timeline["time_sec"], errors="coerce")
    missing_time = timeline["time_sec"].isna()
    if missing_time.any():
        timeline.loc[missing_time, "time_sec"] = timeline.loc[missing_time, "frame_index"] / float(fps or 30.0)
    return timeline.drop_duplicates("frame_index").sort_values("frame_index").reset_index(drop=True)


def _normalize_ball_columns(df: pd.DataFrame, source: str = "existing") -> pd.DataFrame:
    out = df.copy()
    for col in ("frame_index", "time_sec", "ball_x", "ball_y", "ball_x_px", "ball_y_px", "ball_x_m", "ball_y_m", "confidence"):
        if col not in out.columns:
            out[col] = pd.NA
    if out["ball_x_px"].isna().all() and out["ball_x"].notna().any():
        out["ball_x_px"] = out["ball_x"]
    if out["ball_y_px"].isna().all() and out["ball_y"].notna().any():
        out["ball_y_px"] = out["ball_y"]
    if out["ball_x"].isna().all() and out["ball_x_px"].notna().any():
        out["ball_x"] = out["ball_x_px"]
    if out["ball_y"].isna().all() and out["ball_y_px"].notna().any():
        out["ball_y"] = out["ball_y_px"]
    if "coordinate_system" not in out.columns:
        out["coordinate_system"] = "image_px"
    if "detected_flag" not in out.columns:
        out["detected_flag"] = out["ball_x"].notna() & out["ball_y"].notna()
    if "interpolated_flag" not in out.columns:
        out["interpolated_flag"] = False
    if "source" not in out.columns:
        out["source"] = source
    if "manual_required" not in out.columns:
        out["manual_required"] = False
    out["frame_index"] = pd.to_numeric(out["frame_index"], errors="coerce").fillna(0).astype(int)
    out["time_sec"] = pd.to_numeric(out["time_sec"], errors="coerce")
    out["ball_x"] = pd.to_numeric(out["ball_x"], errors="coerce")
    out["ball_y"] = pd.to_numeric(out["ball_y"], errors="coerce")
    out["ball_x_px"] = pd.to_numeric(out["ball_x_px"], errors="coerce")
    out["ball_y_px"] = pd.to_numeric(out["ball_y_px"], errors="coerce")
    out["ball_x_m"] = pd.to_numeric(out["ball_x_m"], errors="coerce")
    out["ball_y_m"] = pd.to_numeric(out["ball_y_m"], errors="coerce")
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.0)
    out["detected_flag"] = out["detected_flag"].fillna(False).astype(str).str.lower().isin({"true", "1", "yes", "y"})
    out["interpolated_flag"] = out["interpolated_flag"].fillna(False).astype(str).str.lower().isin({"true", "1", "yes", "y"})
    out["manual_required"] = out["manual_required"].fillna(False).astype(str).str.lower().isin({"true", "1", "yes", "y"})
    out["coordinate_system"] = out["coordinate_system"].fillna("image_px").astype(str)
    return out.sort_values("frame_index").reset_index(drop=True)


def apply_ball_coordinate_columns(ball_df: pd.DataFrame, pitch_config: dict[str, Any] | None = None) -> pd.DataFrame:
    out = _normalize_ball_columns(ball_df)
    if pitch_config:
        out = add_pitch_coordinates_from_homography(out, "ball_x_px", "ball_y_px", pitch_config, "ball_x_m", "ball_y_m")
    has_m = out["ball_x_m"].notna() & out["ball_y_m"].notna()
    out["coordinate_system"] = "image_px"
    out.loc[has_m, "coordinate_system"] = "pitch_m"
    # Keep legacy aliases as image pixel coordinates for older scripts.
    out["ball_x"] = out["ball_x_px"]
    out["ball_y"] = out["ball_y_px"]
    return out


def _safe_confidence(value: Any, default: float = 1.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except Exception:
        return default


def summarize_ball_tracks(ball_df: pd.DataFrame, source_file: str | Path | None = None) -> dict[str, Any]:
    detected_count = int(ball_df["detected_flag"].sum()) if "detected_flag" in ball_df.columns and not ball_df.empty else 0
    interpolated_count = int(ball_df["interpolated_flag"].sum()) if "interpolated_flag" in ball_df.columns and not ball_df.empty else 0
    source_counts = ball_df["source"].fillna("unknown").astype(str).value_counts().to_dict() if "source" in ball_df.columns and not ball_df.empty else {}
    return {
        "input_source": str(source_file) if source_file else None,
        "total_frames": int(len(ball_df)),
        "detected_frame_count": detected_count,
        "detection_rate": float(detected_count / len(ball_df)) if len(ball_df) else 0.0,
        "interpolated_frame_count": interpolated_count,
        "ball_m_coverage_rate": float((ball_df.get("ball_x_m", pd.Series(index=ball_df.index, dtype=float)).notna() & ball_df.get("ball_y_m", pd.Series(index=ball_df.index, dtype=float)).notna()).sum() / len(ball_df)) if len(ball_df) else 0.0,
        "trajectory_coordinate_system": "pitch_m" if {"ball_x_m", "ball_y_m"}.issubset(ball_df.columns) and ball_df["ball_x_m"].notna().any() else "image_px",
        "source_counts": {str(key): int(value) for key, value in source_counts.items()},
    }


def build_ball_tracks_from_annotations(
    annotations_csv: str | Path,
    all_tracks_csv: str | Path,
    output_csv: str | Path,
    report_json: str | Path,
    ball_trajectory_png: str | Path,
    pitch_config: dict[str, Any] | None = None,
    fps: float = 30.0,
    fallback_frames: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    all_tracks = read_csv_or_empty(all_tracks_csv)
    timeline = _timeline_for_ball(all_tracks, fallback_frames=fallback_frames, fps=fps)
    annotations = _normalize_ball_columns(read_csv_or_empty(annotations_csv), source="manual")
    annotations = annotations.dropna(subset=["ball_x", "ball_y"]).drop_duplicates("frame_index", keep="last")
    annotations = annotations.sort_values("frame_index").reset_index(drop=True)

    warnings: list[str] = []
    if len(annotations) < 2:
        warnings.append("manual点が2点未満です。補間できる区間がないため、保持推定の信頼度は低くなります。")
    if timeline.empty and not annotations.empty:
        min_frame = int(annotations["frame_index"].min())
        max_frame = int(annotations["frame_index"].max())
        timeline = pd.DataFrame(
            {
                "frame_index": list(range(min_frame, max_frame + 1)),
                "time_sec": [frame / float(fps or 30.0) for frame in range(min_frame, max_frame + 1)],
            }
        )

    rows: list[dict[str, Any]] = []
    annotation_by_frame = {int(row.frame_index): row for row in annotations.itertuples(index=False)}
    annotated_frames = [int(frame) for frame in annotations["frame_index"].tolist()]
    max_gap = 0
    jump_warnings: list[str] = []
    if len(annotations) >= 2:
        for prev, current in zip(annotations.itertuples(index=False), annotations.iloc[1:].itertuples(index=False)):
            gap = int(current.frame_index) - int(prev.frame_index)
            max_gap = max(max_gap, gap)
            jump = math.hypot(float(current.ball_x) - float(prev.ball_x), float(current.ball_y) - float(prev.ball_y))
            jump_per_frame = jump / max(1, gap)
            if gap > LARGE_GAP_WARNING_FRAMES:
                warnings.append(f"annotation間隔が長い区間があります: {int(prev.frame_index)}-{int(current.frame_index)} ({gap} frames)")
            if jump > LARGE_JUMP_WARNING_PX or jump_per_frame > LARGE_JUMP_PER_FRAME_PX:
                jump_warnings.append(f"{int(prev.frame_index)}->{int(current.frame_index)} jump={jump:.1f}px ({jump_per_frame:.1f}px/frame)")
    if jump_warnings:
        warnings.append("ボール位置の大きなジャンプ候補があります: " + "; ".join(jump_warnings[:5]))

    for item in timeline.itertuples(index=False):
        frame = int(item.frame_index)
        time_sec = float(item.time_sec)
        row = {
            "frame_index": frame,
            "time_sec": time_sec,
            "ball_x": pd.NA,
            "ball_y": pd.NA,
            "ball_x_px": pd.NA,
            "ball_y_px": pd.NA,
            "ball_x_m": pd.NA,
            "ball_y_m": pd.NA,
            "coordinate_system": "image_px",
            "confidence": 0.0,
            "detected_flag": False,
            "interpolated_flag": False,
            "source": "no_annotation",
            "manual_required": True,
        }
        if frame in annotation_by_frame:
            ann = annotation_by_frame[frame]
            row.update(
                {
                    "ball_x": float(ann.ball_x),
                    "ball_y": float(ann.ball_y),
                    "ball_x_px": float(ann.ball_x_px) if hasattr(ann, "ball_x_px") and pd.notna(ann.ball_x_px) else float(ann.ball_x),
                    "ball_y_px": float(ann.ball_y_px) if hasattr(ann, "ball_y_px") and pd.notna(ann.ball_y_px) else float(ann.ball_y),
                    "confidence": _safe_confidence(ann.confidence, 1.0),
                    "detected_flag": True,
                    "interpolated_flag": False,
                    "source": "manual",
                    "manual_required": bool(getattr(ann, "manual_required", False)),
                }
            )
        elif len(annotated_frames) >= 2 and annotated_frames[0] < frame < annotated_frames[-1]:
            previous_frames = [value for value in annotated_frames if value < frame]
            next_frames = [value for value in annotated_frames if value > frame]
            if previous_frames and next_frames:
                before_frame = previous_frames[-1]
                after_frame = next_frames[0]
                before = annotation_by_frame[before_frame]
                after = annotation_by_frame[after_frame]
                span = max(1, after_frame - before_frame)
                ratio = (frame - before_frame) / span
                row.update(
                    {
                        "ball_x": float(before.ball_x) + (float(after.ball_x) - float(before.ball_x)) * ratio,
                        "ball_y": float(before.ball_y) + (float(after.ball_y) - float(before.ball_y)) * ratio,
                        "ball_x_px": float(before.ball_x_px) + (float(after.ball_x_px) - float(before.ball_x_px)) * ratio,
                        "ball_y_px": float(before.ball_y_px) + (float(after.ball_y_px) - float(before.ball_y_px)) * ratio,
                        "confidence": max(0.1, min(_safe_confidence(before.confidence, 1.0), _safe_confidence(after.confidence, 1.0)) * 0.8),
                        "detected_flag": True,
                        "interpolated_flag": True,
                        "source": "interpolated_manual",
                        "manual_required": False,
                    }
                )
        rows.append(row)

    ball_df = apply_ball_coordinate_columns(pd.DataFrame(rows), pitch_config=pitch_config)
    manual_count = int((ball_df["source"] == "manual").sum()) if not ball_df.empty else 0
    interpolated_count = int((ball_df["source"] == "interpolated_manual").sum()) if not ball_df.empty else 0
    coverage_count = int(ball_df["detected_flag"].sum()) if not ball_df.empty else 0
    report = {
        "input_source": "ball_annotations.csv",
        "manual_point_count": int(len(annotations)),
        "manual_frame_count": manual_count,
        "interpolated_frame_count": interpolated_count,
        "coverage_frame_count": coverage_count,
        "total_frames": int(len(ball_df)),
        "coverage_rate": float(coverage_count / len(ball_df)) if len(ball_df) else 0.0,
        "detected_frame_count": coverage_count,
        "detection_rate": float(coverage_count / len(ball_df)) if len(ball_df) else 0.0,
        "max_gap_frames": int(max_gap),
        "ball_m_coverage_rate": float((ball_df["ball_x_m"].notna() & ball_df["ball_y_m"].notna()).sum() / len(ball_df)) if len(ball_df) else 0.0,
        "trajectory_coordinate_system": "pitch_m" if ball_df["ball_x_m"].notna().any() else "image_px",
        "warnings": warnings,
    }
    write_csv(output_csv, ball_df)
    write_json(report_json, report)
    save_ball_trajectory(ball_df, ball_trajectory_png)
    return ball_df, report


def use_existing_ball_tracks(
    source_csv: str | Path,
    output_csv: str | Path,
    report_json: str | Path,
    ball_trajectory_png: str | Path,
    pitch_config: dict[str, Any] | None = None,
    source_label: str = "existing",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ball_df = apply_ball_coordinate_columns(read_csv_or_empty(source_csv), pitch_config=pitch_config)
    source_path = Path(source_csv)
    output_path = Path(output_csv)
    if source_path.resolve() != output_path.resolve():
        write_csv(output_path, ball_df)
    else:
        write_csv(output_path, ball_df)
    report = summarize_ball_tracks(ball_df, source_file=source_csv)
    report.update({"input_source": source_label, "warnings": []})
    write_json(report_json, report)
    save_ball_trajectory(ball_df, ball_trajectory_png)
    return ball_df, report


def prepare_ball_tracks(
    *,
    video_path: str | Path | None,
    all_tracks_csv: str | Path,
    output_csv: str | Path,
    report_json: str | Path,
    debug_video: str | Path,
    ball_trajectory_png: str | Path,
    corrected_csv: str | Path | None = None,
    annotations_csv: str | Path | None = None,
    interpolation_report_json: str | Path | None = None,
    pitch_config: dict[str, Any] | None = None,
    model: str = "yolov8n.pt",
    device: str = "cpu",
    conf: float = 0.05,
    max_frames: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    corrected_path = Path(corrected_csv) if corrected_csv else None
    annotations_path = Path(annotations_csv) if annotations_csv else None
    output_path = Path(output_csv)
    interpolation_report_path = Path(interpolation_report_json) if interpolation_report_json else output_path.with_name("ball_interpolation_report.json")

    if corrected_path and corrected_path.exists():
        corrected_df = read_csv_or_empty(corrected_path)
        if corrected_df.empty:
            # 空の補正CSVは優先入力として扱わない。誤ってヘッダだけ作られた場合の保険。
            pass
        else:
            ball_df, report = use_existing_ball_tracks(
                corrected_path,
                output_path,
                report_json,
                ball_trajectory_png,
                pitch_config=pitch_config,
                source_label="ball_tracks_corrected.csv",
            )
            write_json(
                interpolation_report_path,
                {
                    "input_source": "ball_tracks_corrected.csv",
                    "manual_point_count": 0,
                    "interpolated_frame_count": int(ball_df["interpolated_flag"].sum()) if "interpolated_flag" in ball_df.columns else 0,
                    "coverage_rate": report.get("detection_rate", 0.0),
                    "max_gap_frames": 0,
                    "warnings": [],
                },
            )
            return ball_df, report

    if annotations_path and annotations_path.exists():
        fallback_frames = int(max_frames or 0)
        ball_df, interpolation_report = build_ball_tracks_from_annotations(
            annotations_path,
            all_tracks_csv,
            output_path,
            interpolation_report_path,
            ball_trajectory_png,
            pitch_config=pitch_config,
            fallback_frames=fallback_frames,
        )
        detection_report = summarize_ball_tracks(ball_df, source_file=annotations_path)
        detection_report.update(
            {
                "input_source": "ball_annotations.csv",
                "manual_point_count": interpolation_report.get("manual_point_count"),
                "coverage_rate": interpolation_report.get("coverage_rate"),
                "warnings": interpolation_report.get("warnings", []),
            }
        )
        write_json(report_json, detection_report)
        return ball_df, detection_report

    if output_path.exists() and not read_csv_or_empty(output_path).empty:
        ball_df, report = use_existing_ball_tracks(
            output_path,
            output_path,
            report_json,
            ball_trajectory_png,
            pitch_config=pitch_config,
            source_label="ball_tracks.csv",
        )
        if not interpolation_report_path.exists():
            write_json(
                interpolation_report_path,
                {
                    "input_source": "ball_tracks.csv",
                    "manual_point_count": 0,
                    "interpolated_frame_count": int(ball_df["interpolated_flag"].sum()) if "interpolated_flag" in ball_df.columns else 0,
                    "coverage_rate": report.get("detection_rate", 0.0),
                    "max_gap_frames": 0,
                    "warnings": [],
                },
            )
        return ball_df, report

    return detect_ball_candidates(
        video_path=video_path,
        all_tracks_csv=all_tracks_csv,
        output_csv=output_path,
        report_json=report_json,
        debug_video=debug_video,
        ball_trajectory_png=ball_trajectory_png,
        pitch_config=pitch_config,
        model=model,
        device=device,
        conf=conf,
        max_frames=max_frames,
    )


def detect_ball_candidates(
    video_path: str | Path | None,
    all_tracks_csv: str | Path,
    output_csv: str | Path,
    report_json: str | Path,
    debug_video: str | Path,
    ball_trajectory_png: str | Path,
    pitch_config: dict[str, Any] | None = None,
    model: str = "yolov8n.pt",
    device: str = "cpu",
    conf: float = 0.05,
    max_frames: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    all_tracks = read_csv_or_empty(all_tracks_csv)
    report: dict[str, Any] = {
        "model": model,
        "device": device,
        "conf": conf,
        "detector_available": False,
        "debug_video_created": False,
        "notes": [],
    }

    try:
        import cv2
        from ultralytics import YOLO
    except Exception as exc:
        ball_df = apply_ball_coordinate_columns(empty_ball_tracks(all_tracks), pitch_config=pitch_config)
        report.update(
            {
                "detector_available": False,
                "error": f"YOLO/OpenCVを読み込めませんでした: {exc}",
                "total_frames": int(len(ball_df)),
                "detected_frame_count": 0,
                "detection_rate": 0.0,
                "ball_m_coverage_rate": 0.0,
                "trajectory_coordinate_system": "pitch_m" if ball_df["ball_x_m"].notna().any() else "image_px",
            }
        )
        write_csv(output_csv, ball_df)
        write_json(report_json, report)
        save_ball_trajectory(ball_df, ball_trajectory_png)
        return ball_df, report

    video_path = Path(video_path) if video_path else None
    if video_path is None or not video_path.exists():
        ball_df = apply_ball_coordinate_columns(empty_ball_tracks(all_tracks), pitch_config=pitch_config)
        report.update(
            {
                "error": f"動画が見つかりません: {video_path}",
                "total_frames": int(len(ball_df)),
                "detected_frame_count": 0,
                "detection_rate": 0.0,
                "ball_m_coverage_rate": 0.0,
                "trajectory_coordinate_system": "pitch_m" if ball_df["ball_x_m"].notna().any() else "image_px",
            }
        )
        write_csv(output_csv, ball_df)
        write_json(report_json, report)
        save_ball_trajectory(ball_df, ball_trajectory_png)
        return ball_df, report

    yolo = YOLO(model)
    names = getattr(yolo, "names", {}) or {}
    ball_class_ids = [int(idx) for idx, name in names.items() if str(name).lower() in BALL_CLASS_NAMES]
    if not ball_class_ids:
        report["notes"].append("YOLOモデルにsports ball/ballクラス名が見つかりません。候補は保存されません。")

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    writer = None
    if width > 0 and height > 0:
        Path(debug_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(debug_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rows: list[dict[str, Any]] = []
    frame_index = 0
    while True:
        if max_frames and frame_index >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        time_sec = frame_index / fps
        best: dict[str, Any] | None = None
        if ball_class_ids:
            results = yolo.predict(frame, classes=ball_class_ids, conf=conf, device=device, verbose=False)
            for result in results:
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for box in boxes:
                    xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
                    confidence = float(box.conf[0].detach().cpu().item())
                    cx = float((xyxy[0] + xyxy[2]) / 2.0)
                    cy = float((xyxy[1] + xyxy[3]) / 2.0)
                    candidate = {"ball_x": cx, "ball_y": cy, "confidence": confidence}
                    if best is None or confidence > best["confidence"]:
                        best = candidate
        row = {
            "frame_index": frame_index,
            "time_sec": time_sec,
            "ball_x": best["ball_x"] if best else pd.NA,
            "ball_y": best["ball_y"] if best else pd.NA,
            "ball_x_px": best["ball_x"] if best else pd.NA,
            "ball_y_px": best["ball_y"] if best else pd.NA,
            "ball_x_m": pd.NA,
            "ball_y_m": pd.NA,
            "coordinate_system": "image_px",
            "confidence": best["confidence"] if best else 0.0,
            "detected_flag": bool(best),
            "interpolated_flag": False,
            "source": "yolo_sports_ball" if best else "not_detected",
        }
        rows.append(row)
        if writer is not None:
            if best:
                cv2.circle(frame, (int(best["ball_x"]), int(best["ball_y"])), 8, (0, 180, 255), 2)
                cv2.putText(frame, f"ball {best['confidence']:.2f}", (int(best["ball_x"]) + 8, int(best["ball_y"]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 2)
            writer.write(frame)
        frame_index += 1
    cap.release()
    if writer is not None:
        writer.release()

    ball_df = apply_ball_coordinate_columns(pd.DataFrame(rows), pitch_config=pitch_config)
    detected_count = int(ball_df["detected_flag"].sum()) if not ball_df.empty else 0
    report.update(
        {
            "detector_available": True,
            "total_frames": int(len(ball_df)),
            "detected_frame_count": detected_count,
            "detection_rate": float(detected_count / len(ball_df)) if len(ball_df) else 0.0,
            "ball_m_coverage_rate": float((ball_df["ball_x_m"].notna() & ball_df["ball_y_m"].notna()).sum() / len(ball_df)) if len(ball_df) else 0.0,
            "trajectory_coordinate_system": "pitch_m" if ball_df["ball_x_m"].notna().any() else "image_px",
            "debug_video_created": writer is not None,
        }
    )
    write_csv(output_csv, ball_df)
    write_json(report_json, report)
    save_ball_trajectory(ball_df, ball_trajectory_png)
    return ball_df, report
