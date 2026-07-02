from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from src.match_analysis.common import load_json_safe, read_csv_or_empty, write_json, write_text
from src.project.project_io import ensure_project_dirs, load_project
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="possession/pass/team_shapeなどの試合解析結果を評価します。")
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--ground-truth-events-csv")
    return parser


def _confidence_summary(series: pd.Series) -> dict[str, float | None]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"mean": None, "median": None, "p10": None, "p90": None}
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "p10": float(values.quantile(0.10)),
        "p90": float(values.quantile(0.90)),
    }


def _write_markdown(path, report: dict[str, Any]) -> None:
    lines = [
        "# Match Analysis Evaluation",
        "",
        f"- mode: {report.get('mode')}",
        "",
        "## Possession",
    ]
    for key, value in report.get("possession", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Pass Detection"])
    for key, value in report.get("passes", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Warnings"])
    for item in report.get("warnings", []):
        lines.append(f"- {item}")
    if report.get("ground_truth"):
        lines.extend(["", "## Ground Truth"])
        for key, value in report["ground_truth"].items():
            lines.append(f"- {key}: {value}")
    write_text(path, "\n".join(lines) + "\n")


def run(args: argparse.Namespace) -> dict[str, Any]:
    _project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    possession = read_csv_or_empty(paths["possession_timeline_csv"])
    passes = read_csv_or_empty(paths["pass_events_csv"])
    possession_report = load_json_safe(paths["possession_report_json"])
    pass_report = load_json_safe(paths["pass_report_json"])
    if possession.empty and passes.empty:
        raise AppError("possession_timeline.csv / pass_events.csv が見つかりません。先に analyze_match.py を実行してください。")

    warnings: list[str] = []
    unknown_rate = float(possession_report.get("unknown_rate") or (possession["possession_team"].eq("unknown").mean() if not possession.empty and "possession_team" in possession.columns else 1.0))
    if unknown_rate > 0.7:
        warnings.append("possession unknown率が高いです。threshold sweepとdebug_possession.pyで原因を確認してください。")
    pass_count = int(len(passes))
    if not possession.empty and pass_count > max(30, len(possession) * 0.2):
        warnings.append("pass candidateが多すぎる可能性があります。possessionの平滑化と距離閾値を確認してください。")

    gt_report = None
    if args.ground_truth_events_csv:
        gt = read_csv_or_empty(args.ground_truth_events_csv)
        gt_report = {
            "ground_truth_event_count": int(len(gt)),
            "event_matching": "placeholder",
            "future_metrics": ["precision", "recall", "event time tolerance matching"],
        }

    report = {
        "mode": "ground_truth" if args.ground_truth_events_csv else "no_ground_truth",
        "possession": {
            "frame_count": int(len(possession)),
            "unknown_rate": unknown_rate,
            "contested_rate": possession_report.get("contested_rate"),
            "confidence_distribution": _confidence_summary(possession["confidence"]) if "confidence" in possession.columns else {},
            "coordinate_system_used": possession_report.get("coordinate_system_used"),
        },
        "passes": {
            "pass_event_count": pass_report.get("pass_event_count", pass_count),
            "candidate_count": pass_report.get("candidate_count"),
            "csv_rows": pass_count,
        },
        "warnings": warnings,
        "ground_truth": gt_report,
    }
    write_json(paths["match_analysis_evaluation_report_json"], report)
    _write_markdown(paths["match_analysis_evaluation_md"], report)
    return report


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(f"match analysis evaluation: {report.get('mode')} unknown_rate={report.get('possession', {}).get('unknown_rate')}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"match analysis evaluationに失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
