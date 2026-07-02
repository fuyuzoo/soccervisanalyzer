from __future__ import annotations

import argparse

from src.match_analysis.ball_detection import prepare_ball_tracks
from src.project.project_io import ensure_project_dirs, load_project, resolve_project_path
from src.utils import AppError, configure_utf8_stdio, load_json, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="試合映像からボール候補を検出します。")
    parser.add_argument("--project", required=True, help="projects/<name> または project.json")
    parser.add_argument("--run-name", help="run名")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--max-frames", type=int, default=0)
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        project, project_dir = load_project(args.project)
        paths = ensure_project_dirs(project_dir, args.run_name)
        video_path = resolve_project_path(project_dir, project.get("video_path"))
        root_pitch_config = project_dir / "cache" / "pitch_config.json"
        pitch_config_path = paths["pitch_config_json"] if paths["pitch_config_json"].exists() else root_pitch_config
        pitch_config = load_json(pitch_config_path) if pitch_config_path.exists() else {}
        _df, report = prepare_ball_tracks(
            video_path=video_path,
            all_tracks_csv=paths["all_tracks_csv"],
            output_csv=paths["ball_tracks_csv"],
            report_json=paths["ball_detection_report_json"],
            debug_video=paths["ball_detection_debug_video"],
            ball_trajectory_png=paths["ball_trajectory_png"],
            corrected_csv=paths["ball_tracks_corrected_csv"],
            annotations_csv=paths["ball_annotations_csv"],
            interpolation_report_json=paths["ball_interpolation_report_json"],
            pitch_config=pitch_config,
            model=args.model,
            device=args.device,
            conf=args.conf,
            max_frames=args.max_frames,
        )
        print_info(f"ball_tracks.csv: {paths['ball_tracks_csv']}")
        print_info(f"detection_rate: {report.get('detection_rate')}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"ボール検出に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
