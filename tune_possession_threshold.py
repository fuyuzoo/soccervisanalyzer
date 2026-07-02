from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd

from src.match_analysis.common import read_csv_or_empty, write_csv, write_json
from src.match_analysis.possession import estimate_possession
from src.project.project_io import ensure_project_dirs, load_project
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


DEFAULT_THRESHOLDS = [4, 6, 8, 10, 12, 15]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="possession距離閾値をスイープしてunknown率を診断します。")
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--thresholds", nargs="*", type=float, default=DEFAULT_THRESHOLDS)
    return parser


def save_sweep_plot(df: pd.DataFrame, path: str | Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("matplotlib is not installed; possession threshold sweep image was not generated.\n", encoding="utf-8")
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.plot(df["threshold_m"], df["unknown_rate"], marker="o", label="unknown")
    plt.plot(df["threshold_m"], df["team_a_rate"], marker="o", label="team_a")
    plt.plot(df["threshold_m"], df["team_b_rate"], marker="o", label="team_b")
    plt.plot(df["threshold_m"], df["contested_rate"], marker="o", label="contested")
    plt.xlabel("max possession distance [m]")
    plt.ylabel("rate")
    plt.title("Possession threshold sweep")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close()


def choose_recommended_threshold(df: pd.DataFrame) -> float | None:
    if df.empty:
        return None
    candidates = df[df["unknown_rate"] <= 0.5]
    if candidates.empty:
        best = df.sort_values(["unknown_rate", "threshold_m"], ascending=[True, True]).iloc[0]
    else:
        best = candidates.sort_values("threshold_m").iloc[0]
    return float(best["threshold_m"])


def run(args: argparse.Namespace) -> dict[str, Any]:
    _project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    if not paths["ball_tracks_csv"].exists():
        raise AppError(f"ball_tracks.csv がありません。先に detect_ball.py または analyze_match.py を実行してください: {paths['ball_tracks_csv']}")
    if not paths["all_tracks_csv"].exists():
        raise AppError(f"all_tracks.csv がありません。先に run_tracker.py を実行してください: {paths['all_tracks_csv']}")

    rows: list[dict[str, Any]] = []
    with TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        for threshold in args.thresholds:
            timeline_path = tmp / f"possession_{threshold:g}.csv"
            report_path = tmp / f"possession_{threshold:g}.json"
            graph_path = tmp / f"possession_{threshold:g}.png"
            timeline, report = estimate_possession(
                paths["ball_tracks_csv"],
                paths["all_tracks_csv"],
                timeline_path,
                report_path,
                graph_path,
                max_possession_distance_m=float(threshold),
            )
            counts = report.get("counts", {})
            total = max(1, int(report.get("total_frames") or len(timeline)))
            rows.append(
                {
                    "threshold_m": float(threshold),
                    "team_a_rate": float(counts.get("team_a", 0) / total),
                    "team_b_rate": float(counts.get("team_b", 0) / total),
                    "contested_rate": float(counts.get("contested", 0) / total),
                    "unknown_rate": float(report.get("unknown_rate") or 0.0),
                    "mean_nearest_distance": report.get("nearest_player_distance_mean"),
                    "median_nearest_distance": report.get("nearest_player_distance_median"),
                    "p90_nearest_distance": report.get("nearest_player_distance_p90"),
                    "coordinate_system_used": report.get("coordinate_system_used"),
                }
            )

    df = pd.DataFrame(rows).sort_values("threshold_m").reset_index(drop=True)
    recommended = choose_recommended_threshold(df)
    report = {
        "thresholds": [float(v) for v in args.thresholds],
        "recommended_threshold_m": recommended,
        "rows": df.to_dict(orient="records"),
        "notes": [
            "unknown_rateだけでなく、contested_rateや実際の映像確認と合わせて閾値を決めてください。",
            "ホモグラフィ誤差が大きい場合は、10m以上の閾値が必要になることがあります。",
        ],
    }
    write_csv(paths["possession_threshold_sweep_csv"], df)
    write_json(paths["possession_threshold_sweep_report_json"], report)
    save_sweep_plot(df, paths["possession_threshold_sweep_png"])
    return report


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(f"recommended_threshold_m: {report.get('recommended_threshold_m')}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"possession閾値スイープに失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
