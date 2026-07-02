from __future__ import annotations

import argparse

from src.match_analysis.possession_debug import generate_possession_debug
from src.project.project_io import ensure_project_dirs, load_project
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="possession判定の距離・座標ズレを可視化診断します。")
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="run名")
    parser.add_argument("--threshold-m", type=float, default=12.0, help="保持判定に使う距離閾値[m]")
    parser.add_argument("--max-frames", type=int, default=24, help="保存する代表フレーム数")
    parser.add_argument(
        "--mode",
        choices=["representative", "every-n", "worst", "best"],
        default="representative",
        help="代表フレームの選び方",
    )
    return parser


def run(args: argparse.Namespace) -> dict:
    _project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    if not paths["ball_tracks_csv"].exists():
        raise AppError(f"ball_tracks.csv が見つかりません。先に detect_ball.py または analyze_match.py を実行してください: {paths['ball_tracks_csv']}")
    if not paths["all_tracks_csv"].exists():
        raise AppError(f"all_tracks.csv が見つかりません。先に run_tracker.py を実行してください: {paths['all_tracks_csv']}")

    return generate_possession_debug(
        ball_tracks_csv=paths["ball_tracks_csv"],
        all_tracks_csv=paths["all_tracks_csv"],
        frames_dir=paths["possession_debug_frames_dir"],
        contact_sheet_png=paths["possession_debug_contact_sheet_png"],
        histogram_png=paths["possession_distance_histogram_png"],
        timeline_png=paths["possession_nearest_distance_timeline_png"],
        report_json=paths["possession_debug_report_json"],
        threshold_m=args.threshold_m,
        max_frames=args.max_frames,
        mode=args.mode,
    )


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(f"possession debug report: {report.get('suspected_issue')}")
        print_info(f"contact sheet: {report.get('outputs', {}).get('contact_sheet_png')}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"possession診断に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
