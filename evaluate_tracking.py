from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from src.match_analysis.common import read_csv_or_empty, write_json, write_text
from src.match_analysis.player_tracks import count_id_switch_candidates, evaluate_track_quality
from src.project.project_io import ensure_project_dirs, load_project
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="全選手tracking結果の研究用評価レポートを生成します。")
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--prediction-csv")
    parser.add_argument("--ground-truth-csv")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    return parser


def _iou(a: pd.Series, b: pd.Series) -> float:
    try:
        ax1, ay1, ax2, ay2 = [float(a[f"bbox_{v}"]) for v in ["x1", "y1", "x2", "y2"]]
        bx1, by1, bx2, by2 = [float(b[f"bbox_{v}"]) for v in ["x1", "y1", "x2", "y2"]]
    except Exception:
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def _simple_iou_matching(pred: pd.DataFrame, gt: pd.DataFrame, threshold: float) -> dict[str, Any]:
    if pred.empty or gt.empty or not {"frame_index", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}.issubset(pred.columns) or not {"frame_index", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}.issubset(gt.columns):
        return {"mode": "ground_truth_present", "implemented": False, "note": "bbox列が不足しているため簡易IoU matchingをスキップしました。"}
    matches = 0
    total_gt = len(gt)
    total_pred = len(pred)
    ious: list[float] = []
    for frame, gt_frame in gt.groupby("frame_index"):
        pred_frame = pred[pred["frame_index"].eq(frame)]
        used_pred: set[int] = set()
        for _, gt_row in gt_frame.iterrows():
            best_iou = 0.0
            best_idx = None
            for pred_idx, pred_row in pred_frame.iterrows():
                if pred_idx in used_pred:
                    continue
                value = _iou(pred_row, gt_row)
                if value > best_iou:
                    best_iou = value
                    best_idx = int(pred_idx)
            if best_idx is not None and best_iou >= threshold:
                used_pred.add(best_idx)
                matches += 1
                ious.append(best_iou)
    return {
        "mode": "ground_truth_present",
        "implemented": True,
        "iou_threshold": float(threshold),
        "matches": int(matches),
        "prediction_count": int(total_pred),
        "ground_truth_count": int(total_gt),
        "precision": float(matches / max(1, total_pred)),
        "recall": float(matches / max(1, total_gt)),
        "mean_iou": float(np.mean(ious)) if ious else None,
        "future_metrics": ["MOTA", "MOTP", "IDF1"],
    }


def _write_markdown(path, report: dict[str, Any]) -> None:
    lines = [
        "# Tracking Evaluation",
        "",
        f"- mode: {report.get('mode')}",
        f"- prediction_csv: {report.get('prediction_csv')}",
        f"- ground_truth_csv: {report.get('ground_truth_csv') or '-'}",
        "",
        "## Summary",
    ]
    for key, value in report.get("summary", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Quality"])
    for key, value in report.get("track_quality", {}).items():
        lines.append(f"- {key}: {value}")
    if report.get("gt_evaluation"):
        lines.extend(["", "## Ground Truth Evaluation"])
        for key, value in report["gt_evaluation"].items():
            lines.append(f"- {key}: {value}")
    write_text(path, "\n".join(lines) + "\n")


def run(args: argparse.Namespace) -> dict[str, Any]:
    _project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    prediction_path = args.prediction_csv or (
        paths["players_tracks_standardized_csv"] if paths["players_tracks_standardized_csv"].exists() else paths["all_tracks_csv"]
    )
    pred = read_csv_or_empty(prediction_path)
    if pred.empty:
        raise AppError(f"prediction CSVが空です: {prediction_path}")
    gt = read_csv_or_empty(args.ground_truth_csv) if args.ground_truth_csv else pd.DataFrame()
    quality, quality_report = evaluate_track_quality(pred)
    frame_counts = pred.groupby("frame_index")["track_id"].nunique() if {"frame_index", "track_id"}.issubset(pred.columns) else pd.Series(dtype=float)
    id_switch_candidates = count_id_switch_candidates(pred)
    summary = {
        "track_count": int(pred["track_id"].nunique()) if "track_id" in pred.columns else 0,
        "row_count": int(len(pred)),
        "frame_count": int(pred["frame_index"].nunique()) if "frame_index" in pred.columns else 0,
        "average_players_per_frame": float(frame_counts.mean()) if not frame_counts.empty else 0.0,
        "players_per_frame_std": float(frame_counts.std()) if len(frame_counts) > 1 else 0.0,
        "id_switch_candidate_count": int(id_switch_candidates),
        "jump_anomaly_count": int((quality.get("quality_reasons", pd.Series(dtype=str)).astype(str).str.contains("jump_outlier")).sum()) if not quality.empty else 0,
    }
    report = {
        "mode": "ground_truth" if args.ground_truth_csv else "no_ground_truth",
        "prediction_csv": str(prediction_path),
        "ground_truth_csv": args.ground_truth_csv,
        "summary": summary,
        "track_quality": quality_report,
        "gt_evaluation": _simple_iou_matching(pred, gt, args.iou_threshold) if args.ground_truth_csv else None,
    }
    write_json(paths["tracking_evaluation_report_json"], report)
    _write_markdown(paths["tracking_evaluation_md"], report)
    return report


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(f"tracking evaluation: {report.get('mode')} tracks={report.get('summary', {}).get('track_count')}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"tracking evaluationに失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
