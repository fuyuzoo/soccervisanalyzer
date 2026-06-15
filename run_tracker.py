from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import pandas as pd

from src.player_detector import YoloPersonDetector
from src.player_tracker import TargetPlayerTracker, TrackRecord
from src.project_io import (
    get_project_paths,
    load_project,
    path_for_project_json,
    resolve_project_path,
    save_project,
)
from src.utils import AppError, ensure_dir, ensure_parent_dir, print_error, print_info
from src.video_io import VideoReader, VideoWriter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="サッカー映像からユーザー指定の1選手を半自動追跡するMVP",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", help="入力mp4動画")
    parser.add_argument("--project", help="projects/<name>/project.json を使う。例: --project match_001")
    parser.add_argument("--output", default="data/output/result.mp4", help="枠付き出力動画")
    parser.add_argument("--csv", default="data/output/track.csv", help="追跡CSV")
    parser.add_argument("--lost-csv", default="data/output/lost_frames.csv", help="lost_flag=true のフレーム一覧CSV")
    parser.add_argument("--log", default="data/output/track_log.json", help="追跡ログJSON")
    parser.add_argument("--trajectory", default="data/output/trajectory.png", help="画像座標の移動軌跡PNG")
    parser.add_argument("--model", help="YOLOモデルのパスまたはモデル名。未指定ならproject設定またはyolov8n.pt")
    parser.add_argument("--start-frame", type=int, default=0, help="対象選手を選択する開始フレーム")
    parser.add_argument("--conf", type=float, default=0.25, help="人物検出の信頼度しきい値")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO推論画像サイズ")
    parser.add_argument("--device", help="auto, cpu, cuda, 0 など。未指定ならproject設定またはauto")
    parser.add_argument("--max-frames", type=int, default=0, help="デバッグ用。0なら最後まで処理")
    parser.add_argument("--reid-max-lost-frames", type=int, default=30, help="近傍再同定を試す最大lostフレーム数")
    parser.add_argument("--reid-max-distance-px", type=float, default=140.0, help="近傍再同定の最大距離px")
    parser.add_argument("--debug-lost-frame-limit", type=int, default=50, help="project使用時に保存するlostデバッグフレーム数の上限")
    parser.add_argument("--no-preview", action="store_true", help="処理中プレビューを表示しない")
    return parser


def select_target_roi(frame) -> tuple[int, int, int, int]:
    print_info("対象選手を矩形選択してください。Enter/Spaceで確定、Escでキャンセルです。")
    roi = cv2.selectROI("Select target player", frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("Select target player")
    x, y, w, h = map(int, roi)
    if w <= 0 or h <= 0:
        raise AppError("対象選手のROI選択がキャンセルされました。")
    return x, y, w, h


def run(args: argparse.Namespace) -> None:
    project = None
    project_dir: Path | None = None
    project_paths: dict[str, Path] | None = None
    debug_frames_dir: Path | None = None
    if args.project:
        project, project_dir = load_project(args.project)
        project_paths = get_project_paths(project_dir)
        project_video_path = resolve_project_path(project_dir, project.get("video_path"))
        if project_video_path is None:
            raise AppError("project.json に video_path がありません。create_project.py で作り直してください。")
        args.video = str(project_video_path)
        args.output = str(project_paths["result_video"])
        args.csv = str(project_paths["tracks_raw_csv"])
        args.lost_csv = str(project_paths["lost_frames_csv"])
        args.log = str(project_paths["track_log_json"])
        args.trajectory = str(project_paths["trajectory_png"])
        args.model = args.model or str(project.get("model") or "yolov8n.pt")
        args.device = args.device or str(project.get("device") or "auto")
        debug_frames_dir = project_paths["debug_frames_dir"]
        ensure_dir(debug_frames_dir)

    if not args.video:
        raise AppError("入力動画が指定されていません。例: python run_tracker.py --video data/input/match.mp4")
    args.model = args.model or "yolov8n.pt"
    args.device = args.device or "auto"

    reader = VideoReader(args.video)
    try:
        from src.visualization import draw_tracking_overlay, save_pixel_trajectory
    except ModuleNotFoundError as exc:
        reader.release()
        raise AppError(
            "可視化ライブラリを読み込めませんでした。\n"
            "仮想環境を有効化し、pip install -r requirements.txt を実行してください。"
        ) from exc

    writer: VideoWriter | None = None
    try:
        info = reader.info
        print_info(f"動画: {info.path} / {info.width}x{info.height} / {info.fps:.2f}fps / {info.frame_count} frames")
        reader.seek(args.start_frame)
        ok, first_frame = reader.read()
        if not ok:
            raise AppError("開始フレームを読み込めませんでした。--start-frame を確認してください。")

        selection_frame = first_frame.copy()
        roi = select_target_roi(first_frame)
        if debug_frames_dir is not None:
            cv2.imwrite(str(debug_frames_dir / f"target_selection_frame_{args.start_frame:06d}.jpg"), selection_frame)

        detector = YoloPersonDetector(args.model, args.conf, args.imgsz, args.device)
        tracker = TargetPlayerTracker(
            fps=info.fps,
            reid_max_lost_frames=args.reid_max_lost_frames,
            reid_max_distance_px=args.reid_max_distance_px,
        )
        writer = VideoWriter(args.output, info.fps, info.width, info.height)

        rows: list[dict] = []
        trajectory_points: list[tuple[int, int]] = []
        processed = 0
        lost_debug_saved = 0

        def process_frame(frame, frame_index: int, initialize: bool = False) -> TrackRecord:
            nonlocal lost_debug_saved
            detections = detector.track_frame(frame)
            if initialize:
                detection = tracker.initialize(detections, roi)
                record = TrackRecord.from_detection(frame_index, frame_index / info.fps, detection, event="initialized")
            else:
                record = tracker.update(frame_index, detections)

            if (
                record.lost_flag
                and debug_frames_dir is not None
                and lost_debug_saved < max(0, args.debug_lost_frame_limit)
            ):
                cv2.imwrite(str(debug_frames_dir / f"lost_frame_{frame_index:06d}.jpg"), frame)
                lost_debug_saved += 1

            if not record.lost_flag and record.foot_x is not None and record.foot_y is not None:
                trajectory_points.append((int(record.foot_x), int(record.foot_y)))
            draw_tracking_overlay(frame, record, trajectory_points, frame_index)
            return record

        frame_index = args.start_frame
        record = process_frame(first_frame, frame_index, initialize=True)
        initial_track_id = record.track_id
        rows.append(asdict(record))
        writer.write(first_frame)
        processed += 1

        if not args.no_preview:
            cv2.imshow("Tracking preview", first_frame)
            cv2.waitKey(1)

        while True:
            if args.max_frames and processed >= args.max_frames:
                break
            ok, frame = reader.read()
            if not ok:
                break
            frame_index += 1
            record = process_frame(frame, frame_index)
            rows.append(asdict(record))
            writer.write(frame)
            processed += 1

            if processed % 100 == 0:
                print_info(f"処理中: {processed} frames / lost={sum(1 for r in rows if r['lost_flag'])}")
            if not args.no_preview:
                cv2.imshow("Tracking preview", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    print_info("Escが押されたため途中終了します。")
                    break

        track_df = pd.DataFrame(rows)
        track_df["frame_width"] = info.width
        track_df["frame_height"] = info.height
        track_df["fps"] = info.fps
        ensure_parent_dir(args.csv)
        track_df.to_csv(args.csv, index=False, encoding="utf-8-sig")

        lost_df = track_df[track_df["lost_flag"].astype(bool)].copy()
        ensure_parent_dir(args.lost_csv)
        lost_df.to_csv(args.lost_csv, index=False, encoding="utf-8-sig")

        save_pixel_trajectory(track_df, args.trajectory, info.width, info.height)

        lost_frame_count = int(track_df["lost_flag"].sum())
        successful_frame_count = int(processed - lost_frame_count)
        tracking_success_rate = float(successful_frame_count / processed if processed else 0.0)
        log = {
            "video": str(info.path),
            "output_video": str(Path(args.output)),
            "track_csv": str(Path(args.csv)),
            "lost_frames_csv": str(Path(args.lost_csv)),
            "trajectory_png": str(Path(args.trajectory)),
            "fps": info.fps,
            "frame_width": info.width,
            "frame_height": info.height,
            "input_video_frame_count": info.frame_count,
            "start_frame": args.start_frame,
            "processed_frames": processed,
            "total_processed_frames": processed,
            "successful_frame_count": successful_frame_count,
            "target_track_id_final": tracker.target_track_id,
            "lost_frame_count": lost_frame_count,
            "tracking_success_rate": tracking_success_rate,
            "reid_count": tracker.reid_count,
            "model": args.model,
            "device": detector.device,
            "project": str(project_dir) if project_dir is not None else None,
            "debug_lost_frames_saved": lost_debug_saved,
        }
        from src.utils import save_json

        save_json(args.log, log)
        if project is not None and project_dir is not None and project_paths is not None:
            project["video_path"] = path_for_project_json(project_dir, info.path)
            project["fps"] = info.fps
            project["frame_width"] = info.width
            project["frame_height"] = info.height
            project["total_frames"] = info.frame_count
            project["model"] = args.model
            project["device"] = str(detector.device)
            project["target_player"] = {
                "start_frame": args.start_frame,
                "initial_roi_xywh": [int(v) for v in roi],
                "initial_track_id": int(initial_track_id) if initial_track_id is not None else None,
                "final_track_id": int(tracker.target_track_id) if tracker.target_track_id is not None else None,
            }
            project["cache_paths"] = project.get("cache_paths", {})
            project["cache_paths"].update(
                {
                    "tracks_raw_csv": path_for_project_json(project_dir, project_paths["tracks_raw_csv"]),
                    "tracks_corrected_csv": path_for_project_json(project_dir, project_paths["tracks_corrected_csv"]),
                    "lost_frames_csv": path_for_project_json(project_dir, project_paths["lost_frames_csv"]),
                    "track_log_json": path_for_project_json(project_dir, project_paths["track_log_json"]),
                    "pitch_config_json": path_for_project_json(project_dir, project_paths["pitch_config_json"]),
                }
            )
            project["output_paths"] = project.get("output_paths", {})
            project["output_paths"].update(
                {
                    "result_video": path_for_project_json(project_dir, project_paths["result_video"]),
                    "trajectory_png": path_for_project_json(project_dir, project_paths["trajectory_png"]),
                }
            )
            project["tracking"] = {
                "start_frame": args.start_frame,
                "processed_frames": processed,
                "total_processed_frames": processed,
                "successful_frame_count": successful_frame_count,
                "lost_frame_count": lost_frame_count,
                "tracking_success_rate": tracking_success_rate,
                "reid_count": tracker.reid_count,
                "debug_lost_frames_saved": lost_debug_saved,
            }
            save_project(project_dir, project)

        print_info(f"完了: {args.output}")
        print_info(f"CSV: {args.csv}")
        print_info(f"lost一覧CSV: {args.lost_csv}")
        print_info(f"ログ: {args.log}")
        print_info(f"軌跡画像: {args.trajectory}")
    finally:
        reader.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.video and not args.project:
        print("使い方例:")
        print("  python run_tracker.py --video data/input/match.mp4 --output data/output/result.mp4 --csv data/output/track.csv")
        print("  python run_tracker.py --project match_001")
        print("\n詳細オプション:")
        parser.print_help()
        return 0
    try:
        run(args)
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except KeyboardInterrupt:
        print_error("ユーザー操作により中断しました。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
