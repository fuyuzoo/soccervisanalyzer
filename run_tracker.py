from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import pandas as pd

from src.core.mask_analytics import add_mask_analytics_columns
from src.player_detector import YoloPersonDetector
from src.player_tracker import TargetPlayerTracker, TrackRecord
from src.project.project_io import (
    ensure_project_dirs,
    get_project_paths,
    load_project,
    path_for_project_json,
    resolve_project_path,
    save_project,
    update_project_run,
    utc_now_iso,
)
from src.utils import AppError, configure_utf8_stdio, ensure_dir, ensure_parent_dir, load_json, print_error, print_info, save_json
from src.video_io import VideoReader, VideoWriter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="サッカー映像からユーザー指定の1選手を半自動追跡するMVP",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", help="入力mp4動画")
    parser.add_argument("--project", help="projects/<name>/project.json を使う。例: --project match_001")
    parser.add_argument("--run-name", help="project/runs/<run-name>/ に結果を保存する。未指定なら従来通りproject直下")
    parser.add_argument("--output", default="data/output/result.mp4", help="枠付き出力動画")
    parser.add_argument("--csv", default="data/output/track.csv", help="追跡CSV")
    parser.add_argument("--all-tracks-csv", default="data/output/all_tracks.csv", help="全人物候補の追跡CSV")
    parser.add_argument("--lost-csv", default="data/output/lost_frames.csv", help="lost_flag=true のフレーム一覧CSV")
    parser.add_argument("--log", default="data/output/track_log.json", help="追跡ログJSON")
    parser.add_argument("--trajectory", default="data/output/trajectory.png", help="画像座標の移動軌跡PNG")
    parser.add_argument("--model", help="YOLOモデルのパスまたはモデル名。未指定ならproject設定またはyolov8n.pt")
    parser.add_argument("--start-frame", type=int, default=0, help="対象選手を選択する開始フレーム")
    parser.add_argument("--tracker", help="bytetrack.yaml または botsort.yaml。未指定ならproject設定またはbytetrack.yaml")
    parser.add_argument("--conf", type=float, help="人物検出の信頼度しきい値。未指定ならproject設定または0.25")
    parser.add_argument("--imgsz", type=int, help="YOLO推論画像サイズ。未指定ならproject設定または1280")
    parser.add_argument("--iou", type=float, help="YOLO NMS IoUしきい値。未指定ならproject設定または0.7")
    parser.add_argument("--device", help="auto, cpu, cuda, 0 など。未指定ならproject設定またはauto")
    parser.add_argument(
        "--target-profile",
        help="既存target_profile.jsonを指定するとROI選択をスキップして再利用する。存在しない場合は保存先として扱う",
    )
    parser.add_argument("--target-team", choices=["team_a", "team_b"], help="対象選手のチームラベル。未指定ならproject設定またはteam_a")
    parser.add_argument(
        "--disable-referee-filter",
        dest="referee_filter_enabled",
        action="store_false",
        help="レフリー除外フィルタを無効にする",
    )
    parser.add_argument(
        "--enable-referee-filter",
        dest="referee_filter_enabled",
        action="store_true",
        help="レフリー除外フィルタを有効にする",
    )
    parser.set_defaults(referee_filter_enabled=None)
    parser.add_argument(
        "--disable-team-filter",
        dest="team_filter_enabled",
        action="store_false",
        help="対象チーム以外を候補から外すフィルタを無効にする",
    )
    parser.add_argument(
        "--enable-team-filter",
        dest="team_filter_enabled",
        action="store_true",
        help="対象チーム以外を候補から外すフィルタを有効にする",
    )
    parser.set_defaults(team_filter_enabled=None)
    parser.add_argument("--max-pixel-jump", type=float, help="前フレーム対象位置から許容する最大ピクセル移動。未指定なら動画幅の5%%")
    parser.add_argument("--max-meter-jump", type=float, help="pitch_configがある場合の最大メートル移動。未指定なら2.0m")
    parser.add_argument(
        "--strict-target-lock",
        dest="strict_target_lock",
        action="store_true",
        help="ゲート外の候補を絶対に対象にしない",
    )
    parser.add_argument(
        "--no-strict-target-lock",
        dest="strict_target_lock",
        action="store_false",
        help="strict target lockを無効にする",
    )
    parser.set_defaults(strict_target_lock=None)
    parser.add_argument("--min-target-score", type=float, help="対象候補として採用する最低スコア。未指定ならproject設定または0.45")
    parser.add_argument(
        "--disable-debug-frames",
        dest="save_debug_frames",
        action="store_false",
        help="project/debug/frames へのデバッグフレーム保存を無効にする",
    )
    parser.add_argument(
        "--save-debug-frames",
        dest="save_debug_frames",
        action="store_true",
        help="project/debug/frames へ候補スコア付きデバッグフレームを保存する",
    )
    parser.set_defaults(save_debug_frames=None)
    parser.add_argument("--max-frames", type=int, default=0, help="デバッグ用。0なら最後まで処理")
    parser.add_argument("--reid-max-lost-frames", type=int, default=30, help="近傍再同定を試す最大lostフレーム数")
    parser.add_argument("--reid-max-distance-px", type=float, default=140.0, help="近傍再同定の最大距離px")
    parser.add_argument("--debug-lost-frame-limit", type=int, default=50, help="project使用時に保存するlostデバッグフレーム数の上限")
    parser.add_argument("--use-sam-mask", action="store_true", help="SAM1 box promptで人物mask特徴を生成しtarget_scoreへ反映する実験機能")
    parser.add_argument("--sam-checkpoint", help="SAM1 checkpoint (.pth) のパス")
    parser.add_argument("--sam-model-type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"], help="SAM1 model type")
    parser.add_argument("--sam-cache-dir", help="SAM mask cacheディレクトリ。未指定ならproject/runのcache/sam_masks")
    parser.add_argument("--sam-frame-step", type=int, default=1, help="SAMを実行するフレーム間隔。1なら毎フレーム候補")
    parser.add_argument("--sam-only-low-confidence", action="store_true", help="低confidence候補だけSAMを実行する")
    parser.add_argument("--sam-min-mask-quality", type=float, default=0.6, help="SAM maskを有効扱いする最低quality")
    parser.add_argument("--sam-weight", type=float, default=0.0, help="target_scoreへSAM補助を反映する重み。0ならSAMは記録のみ")
    parser.add_argument("--sam-min-person-ratio", type=float, default=0.45, help="SAM特徴をスコア/分類に使う最低mask_person_ratio")
    parser.add_argument(
        "--sam-score-mode",
        choices=["off", "weak", "normal"],
        default="off",
        help="SAM特徴を追跡判断に使う方式。offは記録のみ",
    )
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


def load_homography_matrix(
    project_paths: dict[str, Path] | None,
    fallback_project_paths: dict[str, Path] | None = None,
) -> tuple[list[list[float]] | None, Path | None]:
    candidates: list[Path] = []
    if project_paths is not None:
        candidates.append(project_paths["pitch_config_json"])
    if fallback_project_paths is not None:
        candidates.append(fallback_project_paths["pitch_config_json"])
    candidates.append(Path("config/pitch_config.json"))
    for path in candidates:
        if not path.exists():
            continue
        try:
            config = load_json(path)
            matrix = config.get("homography_matrix")
            if matrix:
                print_info(f"pitch_configを読み込みました: {path}")
                return matrix, path
        except Exception as exc:
            print_info(f"pitch_configを読み込めませんでした。メートルゲートは無効です: {path} / {exc}")
    return None, None


def candidate_to_all_track_row(candidate, frame_index: int, time_sec: float) -> dict:
    det = candidate.detection
    x1, y1, x2, y2 = det.bbox
    foot_x, foot_y = det.foot
    color_features = {
        "dominant_colors_hsv": (candidate.color_features or {}).get("dominant_colors_hsv", []),
        "masked_dominant_colors_hsv": (candidate.color_features or {}).get("masked_dominant_colors_hsv", []),
        "color_similarity": candidate.color_similarity,
        "masked_color_similarity": candidate.masked_color_similarity,
        "team_score": candidate.team_score,
    }
    return {
        "frame_index": frame_index,
        "time_sec": time_sec,
        "track_id": det.track_id,
        "bbox": json.dumps([x1, y1, x2, y2], ensure_ascii=False),
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_x2": x2,
        "bbox_y2": y2,
        "foot_x": foot_x,
        "foot_y": foot_y,
        "confidence": det.confidence,
        "role_label": candidate.role_label,
        "role_score": candidate.role_score,
        "team_label": candidate.team_label,
        "team_confidence": candidate.team_score,
        "masked_team_label": candidate.masked_team_label,
        "masked_team_confidence": candidate.masked_color_similarity if candidate.masked_team_label else None,
        "masked_role_label": candidate.masked_role_label,
        "masked_role_score": candidate.masked_role_score,
        "color_features": json.dumps(color_features, ensure_ascii=False),
        "pitch_x_m": candidate.pitch_x_m,
        "pitch_y_m": candidate.pitch_y_m,
        "target_score": candidate.target_score,
        "gate_pass": candidate.gate_pass,
        "gate_reason": candidate.gate_reason,
        "mask_available": candidate.mask_available,
        "mask_person_ratio": candidate.mask_person_ratio,
        "mask_quality_score": candidate.mask_quality_score,
        "masked_color_similarity": candidate.masked_color_similarity,
        "sam_model_type": candidate.sam_model_type,
        "sam_used": candidate.sam_used,
    }


def bbox_to_roi_xywh(bbox: list | tuple) -> tuple[int, int, int, int]:
    if len(bbox) < 4:
        raise AppError("target_profile.json の initial_bbox が不正です。")
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    x = int(round(x1))
    y = int(round(y1))
    w = int(round(x2 - x1))
    h = int(round(y2 - y1))
    if w <= 0 or h <= 0:
        raise AppError("target_profile.json の initial_bbox の幅または高さが不正です。")
    return x, y, w, h


def run(args: argparse.Namespace) -> None:
    project = None
    project_dir: Path | None = None
    project_paths: dict[str, Path] | None = None
    root_project_paths: dict[str, Path] | None = None
    debug_frames_dir: Path | None = None
    explicit_target_profile = Path(args.target_profile) if args.target_profile else None
    target_profile_source_path: Path | None = None
    target_profile_override: dict | None = None
    if explicit_target_profile is not None and explicit_target_profile.exists():
        target_profile_source_path = explicit_target_profile
        target_profile_override = load_json(target_profile_source_path)
    if args.project:
        project, project_dir = load_project(args.project)
        root_project_paths = get_project_paths(project_dir)
        project_paths = ensure_project_dirs(project_dir, run_name=args.run_name)
        project_video_path = resolve_project_path(project_dir, project.get("video_path"))
        if project_video_path is None:
            raise AppError("project.json に video_path がありません。create_project.py で作り直してください。")
        args.video = str(project_video_path)
        args.output = str(project_paths["result_video"])
        args.csv = str(project_paths["tracks_raw_csv"])
        args.all_tracks_csv = str(project_paths["all_tracks_csv"])
        args.lost_csv = str(project_paths["lost_frames_csv"])
        args.log = str(project_paths["track_log_json"])
        args.trajectory = str(project_paths["trajectory_png"])
        args.target_profile = str(project_paths["target_profile_json"])
        args.model = args.model or str(project.get("model") or "yolov8n.pt")
        args.device = args.device or str(project.get("device") or "auto")
        args.tracker = args.tracker or str(project.get("tracker") or "bytetrack.yaml")
        args.imgsz = args.imgsz if args.imgsz is not None else int(project.get("imgsz") or 1280)
        args.conf = args.conf if args.conf is not None else float(project.get("conf") or 0.25)
        args.iou = args.iou if args.iou is not None else float(project.get("iou") or 0.7)
        args.target_team = args.target_team or str(project.get("target_team") or project.get("target_player", {}).get("target_team") or "team_a")
        args.min_target_score = (
            args.min_target_score if args.min_target_score is not None else float(project.get("min_target_score") or 0.45)
        )
        args.max_pixel_jump = args.max_pixel_jump if args.max_pixel_jump is not None else project.get("max_pixel_jump")
        args.max_meter_jump = (
            args.max_meter_jump if args.max_meter_jump is not None else float(project.get("max_meter_jump") or 2.0)
        )
        if args.referee_filter_enabled is None:
            args.referee_filter_enabled = bool(project.get("referee_filter_enabled", True))
        if args.team_filter_enabled is None:
            args.team_filter_enabled = bool(project.get("team_filter_enabled", True))
        if args.strict_target_lock is None:
            args.strict_target_lock = bool(project.get("strict_target_lock", False))
        if args.save_debug_frames is None:
            args.save_debug_frames = True
        debug_frames_dir = project_paths["debug_frames_dir"]
        if args.save_debug_frames:
            ensure_dir(debug_frames_dir)

    if not args.video:
        raise AppError("入力動画が指定されていません。例: python run_tracker.py --video data/input/match.mp4")
    args.model = args.model or "yolov8n.pt"
    args.device = args.device or "auto"
    args.tracker = args.tracker or "bytetrack.yaml"
    args.imgsz = int(args.imgsz if args.imgsz is not None else 1280)
    args.conf = float(args.conf if args.conf is not None else 0.25)
    args.iou = float(args.iou if args.iou is not None else 0.7)
    args.target_team = args.target_team or "team_a"
    args.min_target_score = float(args.min_target_score if args.min_target_score is not None else 0.45)
    args.max_meter_jump = float(args.max_meter_jump if args.max_meter_jump is not None else 2.0)
    if args.referee_filter_enabled is None:
        args.referee_filter_enabled = True
    if args.team_filter_enabled is None:
        args.team_filter_enabled = True
    if args.strict_target_lock is None:
        args.strict_target_lock = False
    if args.save_debug_frames is None:
        args.save_debug_frames = bool(args.project)
    if target_profile_source_path is not None and not args.project:
        args.target_profile = str(Path(args.csv).with_name("target_profile.json"))
    args.target_profile = args.target_profile or str(Path(args.csv).with_name("target_profile.json"))
    args.all_tracks_csv = args.all_tracks_csv or str(Path(args.csv).with_name("all_tracks.csv"))
    if args.sam_cache_dir is None:
        if project_paths is not None:
            args.sam_cache_dir = str(project_paths["cache_dir"] / "sam_masks")
        else:
            args.sam_cache_dir = str(Path(args.csv).parent / "sam_masks")

    reader = VideoReader(args.video)
    try:
        from src.visualization import draw_candidate_debug_overlay, draw_tracking_overlay, save_pixel_trajectory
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
        if args.max_pixel_jump is None:
            args.max_pixel_jump = max(1.0, float(info.width) * 0.05)
        homography_matrix, pitch_config_used_path = load_homography_matrix(project_paths, root_project_paths)
        if homography_matrix is None:
            print_info("pitch_configがないため、メートル単位のワープ防止ゲートは無効です。")
        sam_mask_provider = None
        if args.use_sam_mask:
            if not args.sam_checkpoint:
                raise AppError(
                    "--use-sam-mask を使う場合は --sam-checkpoint を指定してください。\n"
                    "checkpointはリポジトリに含めず、各自でダウンロードしてください。"
                )
            from src.core.sam_mask import SamMaskProvider

            sam_mask_provider = SamMaskProvider(
                checkpoint=args.sam_checkpoint,
                model_type=args.sam_model_type,
                device=args.device,
                cache_dir=args.sam_cache_dir,
                frame_step=args.sam_frame_step,
                only_low_confidence=args.sam_only_low_confidence,
                min_mask_quality=args.sam_min_mask_quality,
            )
            sam_mask_provider.setup()
            print_info(f"SAM maskを有効化しました: model={args.sam_model_type} cache={args.sam_cache_dir}")
        if target_profile_override is not None:
            if target_profile_override.get("initial_frame") is None or not target_profile_override.get("initial_bbox"):
                raise AppError("指定されたtarget_profile.jsonには initial_frame / initial_bbox が必要です。")
            args.start_frame = int(target_profile_override["initial_frame"])
            print_info(f"既存target_profileを使用します: {target_profile_source_path}")
            print_info(f"ROI選択をスキップし、initial_frame={args.start_frame} / initial_bboxを使用します。")
        reader.seek(args.start_frame)
        ok, first_frame = reader.read()
        if not ok:
            raise AppError("開始フレームを読み込めませんでした。--start-frame を確認してください。")

        selection_frame = first_frame.copy()
        if target_profile_override is not None:
            roi = bbox_to_roi_xywh(target_profile_override["initial_bbox"])
        else:
            roi = select_target_roi(first_frame)
        if args.save_debug_frames and debug_frames_dir is not None:
            cv2.imwrite(str(debug_frames_dir / f"target_selection_frame_{args.start_frame:06d}.jpg"), selection_frame)

        detector = YoloPersonDetector(
            model_path=args.model,
            conf=args.conf,
            imgsz=args.imgsz,
            iou=args.iou,
            device=args.device,
            tracker_config=args.tracker,
        )
        tracker = TargetPlayerTracker(
            fps=info.fps,
            reid_max_lost_frames=args.reid_max_lost_frames,
            reid_max_distance_px=args.reid_max_distance_px,
            referee_filter_enabled=args.referee_filter_enabled,
            team_filter_enabled=args.team_filter_enabled,
            target_team=args.target_team,
            max_pixel_jump=float(args.max_pixel_jump),
            max_meter_jump=float(args.max_meter_jump) if homography_matrix is not None else None,
            strict_target_lock=args.strict_target_lock,
            min_target_score=args.min_target_score,
            homography_matrix=homography_matrix,
            sam_mask_provider=sam_mask_provider,
            sam_weight=args.sam_weight if args.use_sam_mask else 0.0,
            sam_min_person_ratio=args.sam_min_person_ratio,
            sam_score_mode=args.sam_score_mode if args.use_sam_mask else "off",
        )
        writer = VideoWriter(args.output, info.fps, info.width, info.height)

        rows: list[dict] = []
        all_track_rows: list[dict] = []
        trajectory_points: list[tuple[int, int]] = []
        processed = 0
        lost_debug_saved = 0
        score_debug_saved = 0

        def process_frame(frame, frame_index: int, initialize: bool = False) -> TrackRecord:
            nonlocal lost_debug_saved, score_debug_saved
            detections = detector.track_frame(frame)
            if initialize:
                detection = tracker.initialize(
                    frame,
                    frame_index,
                    detections,
                    roi,
                    target_profile_override=target_profile_override,
                )
                selected_candidate = next(
                    (
                        candidate
                        for candidate in tracker.last_candidates
                        if candidate.detection.track_id == detection.track_id
                    ),
                    None,
                )
                record = TrackRecord.from_detection(
                    frame_index,
                    frame_index / info.fps,
                    detection,
                    event="initialized",
                    candidate=selected_candidate,
                )
            else:
                record = tracker.update(frame, frame_index, detections)

            record.tracker_name = str(args.tracker)
            record.imgsz = int(args.imgsz)
            record.conf_threshold = float(args.conf)
            record.iou_threshold = float(args.iou)
            for candidate in tracker.last_candidates:
                all_track_rows.append(candidate_to_all_track_row(candidate, frame_index, frame_index / info.fps))

            if (
                args.save_debug_frames
                and record.lost_flag
                and debug_frames_dir is not None
                and lost_debug_saved < max(0, args.debug_lost_frame_limit)
            ):
                debug_frame = frame.copy()
                draw_candidate_debug_overlay(debug_frame, tracker.last_candidates, tracker.target_track_id, record.lost_flag)
                cv2.imwrite(str(debug_frames_dir / f"lost_frame_{frame_index:06d}.jpg"), debug_frame)
                lost_debug_saved += 1
            if (
                args.save_debug_frames
                and debug_frames_dir is not None
                and (initialize or record.event or record.lost_flag)
                and score_debug_saved < max(0, args.debug_lost_frame_limit)
            ):
                debug_frame = frame.copy()
                draw_candidate_debug_overlay(debug_frame, tracker.last_candidates, tracker.target_track_id, record.lost_flag)
                cv2.imwrite(str(debug_frames_dir / f"candidate_scores_{frame_index:06d}.jpg"), debug_frame)
                score_debug_saved += 1

            if not record.lost_flag and record.foot_x is not None and record.foot_y is not None:
                trajectory_points.append((int(record.foot_x), int(record.foot_y)))
            draw_tracking_overlay(frame, record, trajectory_points, frame_index)
            return record

        frame_index = args.start_frame
        record = process_frame(first_frame, frame_index, initialize=True)
        initial_track_id = record.track_id
        if tracker.target_profile is not None:
            save_json(args.target_profile, tracker.target_profile)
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
        track_df["tracker_name"] = str(args.tracker)
        track_df["imgsz"] = int(args.imgsz)
        track_df["conf_threshold"] = float(args.conf)
        track_df["iou_threshold"] = float(args.iou)
        track_df["sam_score_mode"] = str(args.sam_score_mode if args.use_sam_mask else "off")
        track_df["sam_weight"] = float(args.sam_weight if args.use_sam_mask else 0.0)
        track_df["sam_min_person_ratio"] = float(args.sam_min_person_ratio)
        track_df["sam_min_mask_quality"] = float(args.sam_min_mask_quality)
        track_df["sam_effect_enabled"] = bool(args.use_sam_mask and args.sam_score_mode != "off" and args.sam_weight > 0.0)
        track_df["target_profile_source"] = str(target_profile_source_path) if target_profile_source_path is not None else str(Path(args.target_profile))
        track_df = add_mask_analytics_columns(track_df)
        ensure_parent_dir(args.csv)
        track_df.to_csv(args.csv, index=False, encoding="utf-8-sig")
        sam_assisted_csv = None
        if args.use_sam_mask:
            sam_assisted_csv = Path(args.csv).with_name("tracks_sam_assisted.csv")
            track_df.to_csv(sam_assisted_csv, index=False, encoding="utf-8-sig")

        all_tracks_df = pd.DataFrame(all_track_rows)
        if not all_tracks_df.empty:
            all_tracks_df["sam_score_mode"] = str(args.sam_score_mode if args.use_sam_mask else "off")
            all_tracks_df["sam_weight"] = float(args.sam_weight if args.use_sam_mask else 0.0)
            all_tracks_df["sam_min_person_ratio"] = float(args.sam_min_person_ratio)
            all_tracks_df["sam_min_mask_quality"] = float(args.sam_min_mask_quality)
            all_tracks_df["sam_effect_enabled"] = bool(args.use_sam_mask and args.sam_score_mode != "off" and args.sam_weight > 0.0)
            all_tracks_df["target_profile_source"] = str(target_profile_source_path) if target_profile_source_path is not None else str(Path(args.target_profile))
            all_tracks_df = add_mask_analytics_columns(all_tracks_df)
        ensure_parent_dir(args.all_tracks_csv)
        all_tracks_df.to_csv(args.all_tracks_csv, index=False, encoding="utf-8-sig")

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
            "sam_assisted_csv": str(sam_assisted_csv) if sam_assisted_csv is not None else None,
            "all_tracks_csv": str(Path(args.all_tracks_csv)),
            "lost_frames_csv": str(Path(args.lost_csv)),
            "trajectory_png": str(Path(args.trajectory)),
            "target_profile_json": str(Path(args.target_profile)),
            "target_profile_source": str(target_profile_source_path) if target_profile_source_path is not None else str(Path(args.target_profile)),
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
            "tracker": args.tracker,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "referee_filter_enabled": args.referee_filter_enabled,
            "team_filter_enabled": args.team_filter_enabled,
            "target_team": args.target_team,
            "strict_target_lock": args.strict_target_lock,
            "min_target_score": args.min_target_score,
            "max_pixel_jump": args.max_pixel_jump,
            "max_meter_jump": args.max_meter_jump if homography_matrix is not None else None,
            "meter_gate_enabled": homography_matrix is not None,
            "project": str(project_dir) if project_dir is not None else None,
            "run_name": args.run_name,
            "pitch_config_used": str(pitch_config_used_path) if pitch_config_used_path is not None else None,
            "debug_lost_frames_saved": lost_debug_saved,
            "debug_score_frames_saved": score_debug_saved,
            "use_sam_mask": bool(args.use_sam_mask),
            "sam_checkpoint": str(args.sam_checkpoint) if args.sam_checkpoint else None,
            "sam_model_type": str(args.sam_model_type) if args.use_sam_mask else None,
            "sam_cache_dir": str(args.sam_cache_dir) if args.use_sam_mask else None,
            "sam_frame_step": int(args.sam_frame_step),
            "sam_only_low_confidence": bool(args.sam_only_low_confidence),
            "sam_min_mask_quality": float(args.sam_min_mask_quality),
            "sam_weight": float(args.sam_weight),
            "sam_min_person_ratio": float(args.sam_min_person_ratio),
            "sam_score_mode": str(args.sam_score_mode if args.use_sam_mask else "off"),
        }
        save_json(args.log, log)
        if project is not None and project_dir is not None and project_paths is not None:
            target_player_data = {
                "start_frame": args.start_frame,
                "initial_roi_xywh": [int(v) for v in roi],
                "initial_track_id": int(initial_track_id) if initial_track_id is not None else None,
                "final_track_id": int(tracker.target_track_id) if tracker.target_track_id is not None else None,
                "profile_path": path_for_project_json(project_dir, project_paths["target_profile_json"]),
                "profile_source": path_for_project_json(project_dir, target_profile_source_path) if target_profile_source_path is not None else path_for_project_json(project_dir, project_paths["target_profile_json"]),
                "target_team": str(args.target_team),
            }
            tracking_data = {
                "start_frame": args.start_frame,
                "processed_frames": processed,
                "total_processed_frames": processed,
                "successful_frame_count": successful_frame_count,
                "lost_frame_count": lost_frame_count,
                "tracking_success_rate": tracking_success_rate,
                "reid_count": tracker.reid_count,
                "debug_lost_frames_saved": lost_debug_saved,
                "debug_score_frames_saved": score_debug_saved,
                "tracker": str(args.tracker),
                "imgsz": int(args.imgsz),
                "conf": float(args.conf),
                "iou": float(args.iou),
                "referee_filter_enabled": bool(args.referee_filter_enabled),
                "team_filter_enabled": bool(args.team_filter_enabled),
                "target_team": str(args.target_team),
                "strict_target_lock": bool(args.strict_target_lock),
                "min_target_score": float(args.min_target_score),
                "max_pixel_jump": float(args.max_pixel_jump),
                "max_meter_jump": float(args.max_meter_jump) if homography_matrix is not None else None,
                "meter_gate_enabled": homography_matrix is not None,
                "use_sam_mask": bool(args.use_sam_mask),
                "sam_model_type": str(args.sam_model_type) if args.use_sam_mask else None,
                "sam_cache_dir": path_for_project_json(project_dir, args.sam_cache_dir) if args.use_sam_mask else None,
                "sam_frame_step": int(args.sam_frame_step),
                "sam_only_low_confidence": bool(args.sam_only_low_confidence),
                "sam_min_mask_quality": float(args.sam_min_mask_quality),
                "sam_weight": float(args.sam_weight),
                "sam_min_person_ratio": float(args.sam_min_person_ratio),
                "sam_score_mode": str(args.sam_score_mode if args.use_sam_mask else "off"),
            }
            cache_paths = {
                "tracks_raw_csv": path_for_project_json(project_dir, project_paths["tracks_raw_csv"]),
                "all_tracks_csv": path_for_project_json(project_dir, project_paths["all_tracks_csv"]),
                "tracks_corrected_csv": path_for_project_json(project_dir, project_paths["tracks_corrected_csv"]),
                "tracks_sam_assisted_csv": path_for_project_json(project_dir, sam_assisted_csv) if sam_assisted_csv is not None else None,
                "lost_frames_csv": path_for_project_json(project_dir, project_paths["lost_frames_csv"]),
                "track_log_json": path_for_project_json(project_dir, project_paths["track_log_json"]),
                "target_profile_json": path_for_project_json(project_dir, project_paths["target_profile_json"]),
                "pitch_config_json": path_for_project_json(project_dir, project_paths["pitch_config_json"]),
                "sam_masks_dir": path_for_project_json(project_dir, args.sam_cache_dir) if args.use_sam_mask else None,
            }
            output_paths = {
                "result_video": path_for_project_json(project_dir, project_paths["result_video"]),
                "trajectory_png": path_for_project_json(project_dir, project_paths["trajectory_png"]),
            }
            run_config = {
                "run_name": args.run_name,
                "created_at": utc_now_iso(),
                "tracker": str(args.tracker),
                "model": str(args.model),
                "device": str(detector.device),
                "imgsz": int(args.imgsz),
                "conf": float(args.conf),
                "iou": float(args.iou),
                "strict_target_lock": bool(args.strict_target_lock),
                "min_target_score": float(args.min_target_score),
                "max_pixel_jump": float(args.max_pixel_jump),
                "referee_filter": bool(args.referee_filter_enabled),
                "team_filter": bool(args.team_filter_enabled),
                "pitch_config_used": str(pitch_config_used_path) if pitch_config_used_path is not None else None,
                "use_sam_mask": bool(args.use_sam_mask),
                "sam_checkpoint": str(args.sam_checkpoint) if args.sam_checkpoint else None,
                "sam_model_type": str(args.sam_model_type) if args.use_sam_mask else None,
                "sam_cache_dir": path_for_project_json(project_dir, args.sam_cache_dir) if args.use_sam_mask else None,
                "sam_frame_step": int(args.sam_frame_step),
                "sam_only_low_confidence": bool(args.sam_only_low_confidence),
                "sam_min_mask_quality": float(args.sam_min_mask_quality),
                "sam_weight": float(args.sam_weight),
                "sam_min_person_ratio": float(args.sam_min_person_ratio),
                "sam_score_mode": str(args.sam_score_mode if args.use_sam_mask else "off"),
                "target_profile_source": path_for_project_json(project_dir, target_profile_source_path) if target_profile_source_path is not None else path_for_project_json(project_dir, project_paths["target_profile_json"]),
                "cache_paths": cache_paths,
                "output_paths": output_paths,
                "tracking": tracking_data,
            }
            if args.run_name:
                save_json(project_paths["run_config_json"], run_config)
                update_project_run(
                    project,
                    args.run_name,
                    {
                        "run_name": args.run_name,
                        "run_dir": path_for_project_json(project_dir, project_paths["run_dir"]),
                        "run_config_json": path_for_project_json(project_dir, project_paths["run_config_json"]),
                        "cache_paths": cache_paths,
                        "output_paths": output_paths,
                        "target_player": target_player_data,
                        "tracking": tracking_data,
                    },
                )
            else:
                project["video_path"] = path_for_project_json(project_dir, info.path)
                project["fps"] = info.fps
                project["frame_width"] = info.width
                project["frame_height"] = info.height
                project["total_frames"] = info.frame_count
                project["model"] = args.model
                project["device"] = str(detector.device)
                project["tracker"] = str(args.tracker)
                project["imgsz"] = int(args.imgsz)
                project["conf"] = float(args.conf)
                project["iou"] = float(args.iou)
                project["referee_filter_enabled"] = bool(args.referee_filter_enabled)
                project["team_filter_enabled"] = bool(args.team_filter_enabled)
                project["target_team"] = str(args.target_team)
                project["strict_target_lock"] = bool(args.strict_target_lock)
                project["min_target_score"] = float(args.min_target_score)
                project["max_pixel_jump"] = float(args.max_pixel_jump)
                project["max_meter_jump"] = float(args.max_meter_jump)
                project["debug_frames_enabled"] = bool(args.save_debug_frames)
                project["target_player"] = target_player_data
                project["cache_paths"] = project.get("cache_paths", {})
                project["cache_paths"].update(cache_paths)
                project["output_paths"] = project.get("output_paths", {})
                project["output_paths"].update(output_paths)
                project["tracking"] = tracking_data
            save_project(project_dir, project)

        print_info(f"完了: {args.output}")
        print_info(f"CSV: {args.csv}")
        print_info(f"全選手トラックCSV: {args.all_tracks_csv}")
        print_info(f"lost一覧CSV: {args.lost_csv}")
        print_info(f"ログ: {args.log}")
        print_info(f"対象選手プロファイル: {args.target_profile}")
        print_info(f"軌跡画像: {args.trajectory}")
    finally:
        reader.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main() -> int:
    configure_utf8_stdio()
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
