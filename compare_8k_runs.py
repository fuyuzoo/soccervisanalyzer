from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.project.project_io import ensure_project_dirs, load_project, save_project, update_project_run, utc_now_iso
from src.utils import AppError, configure_utf8_stdio, load_json, print_error, print_info, save_json

DEFAULT_RUNS = ["quick_test_300", "quality_test_600", "high_quality_1200"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare safe 8K tracking test runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> or project.json")
    parser.add_argument("--runs", nargs="*", default=DEFAULT_RUNS, help="Run names to compare")
    return parser


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return load_json(path)
    except Exception:
        return {}


def metric(*sources: dict[str, Any], key: str) -> Any:
    for source in sources:
        if isinstance(source, dict) and source.get(key) is not None:
            return source.get(key)
    return None


def summarize_run(project_dir: Path, run_name: str) -> dict[str, Any]:
    paths = ensure_project_dirs(project_dir, run_name=run_name)
    log = read_json(paths["track_log_json"])
    summary = read_json(paths["summary_json"])
    validation = read_json(paths["validation_report_json"])
    rows = None
    if paths["tracks_raw_csv"].exists():
        try:
            df = pd.read_csv(paths["tracks_raw_csv"], usecols=lambda c: c in {"target_score"})
            if "target_score" in df.columns:
                rows = float(pd.to_numeric(df["target_score"], errors="coerce").mean())
        except Exception:
            rows = None
    return {
        "run_name": run_name,
        "exists": paths["track_log_json"].exists() or paths["tracks_raw_csv"].exists(),
        "tracking_success_rate": metric(log, summary, key="tracking_success_rate"),
        "lost_frame_count": metric(log, summary, key="lost_frame_count"),
        "average_target_score": rows,
        "processing_time_sec": metric(log, key="processing_time_sec"),
        "fps_processed": metric(log, key="fps_processed"),
        "processed_frames": metric(log, key="processed_frames"),
        "total_distance_m": metric(summary, key="total_distance_m"),
        "max_speed_km_h": metric(summary, key="max_speed_km_h"),
        "validation_status": validation.get("overall_status") or validation.get("status"),
    }


def save_plot(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    plot_df = df[df["exists"].astype(bool)].copy()
    if plot_df.empty:
        axes[0].text(0.5, 0.5, "No runs found", ha="center", va="center")
        axes[1].axis("off")
    else:
        axes[0].bar(plot_df["run_name"], pd.to_numeric(plot_df["tracking_success_rate"], errors="coerce") * 100.0, color="#2f81f7")
        axes[0].set_ylabel("Success rate (%)")
        axes[0].set_ylim(0, 100)
        axes[0].set_title("8K Run Tracking Quality")
        axes[0].tick_params(axis="x", rotation=20)
        axes[1].bar(plot_df["run_name"], pd.to_numeric(plot_df["lost_frame_count"], errors="coerce"), color="#f97316")
        axes[1].set_ylabel("Lost frames")
        axes[1].tick_params(axis="x", rotation=20)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        project, project_dir = load_project(args.project)
        root_paths = ensure_project_dirs(project_dir)
        rows = [summarize_run(project_dir, run_name) for run_name in args.runs]
        df = pd.DataFrame(rows)
        out_csv = root_paths["outputs_dir"] / "8k_run_comparison.csv"
        out_png = root_paths["outputs_dir"] / "8k_run_comparison.png"
        out_json = root_paths["outputs_dir"] / "8k_run_comparison_report.json"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        save_plot(df, out_png)
        best_run = None
        if not df.empty and "tracking_success_rate" in df.columns:
            valid = df[df["exists"].astype(bool)].copy()
            if not valid.empty:
                valid["tracking_success_rate_num"] = pd.to_numeric(valid["tracking_success_rate"], errors="coerce")
                valid = valid.sort_values(["tracking_success_rate_num", "lost_frame_count"], ascending=[False, True])
                best_run = str(valid.iloc[0]["run_name"])
        report = {
            "project": str(project_dir),
            "created_at": utc_now_iso(),
            "runs": rows,
            "best_run_candidate": best_run,
            "outputs": {"csv": str(out_csv), "png": str(out_png)},
        }
        save_json(out_json, report)
        project["eight_k_run_comparison"] = {"report_json": str(out_json), "csv": str(out_csv), "png": str(out_png), "best_run_candidate": best_run}
        save_project(project_dir, project)
        print_info(f"Saved: {out_csv}")
        print_info(f"Saved: {out_png}")
        print_info(f"Saved: {out_json}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
