from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.utils import configure_utf8_stdio, ensure_dir, save_json


def main() -> int:
    configure_utf8_stdio()
    input_dir = Path("data/input")
    output_dir = Path("data/output")
    config_dir = Path("config")
    ensure_dir(input_dir)
    ensure_dir(output_dir)
    ensure_dir(config_dir)

    video_path = input_dir / "dummy_match.mp4"
    csv_path = output_dir / "dummy_track.csv"
    config_path = config_dir / "dummy_pitch_config.json"

    width, height = 1280, 720
    fps = 30.0
    frame_count = 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("ダミー動画を書き出せませんでした。")

    rows: list[dict] = []
    for frame_index in range(frame_count):
        t = frame_index / fps
        frame = np.full((height, width, 3), (60, 130, 70), dtype=np.uint8)
        cv2.rectangle(frame, (120, 80), (1160, 640), (230, 230, 230), 3)
        cv2.line(frame, (640, 80), (640, 640), (230, 230, 230), 2)
        cv2.circle(frame, (640, 360), 70, (230, 230, 230), 2)

        x = 220 + frame_index * 3.2
        y = 360 + 90 * np.sin(frame_index / 30.0)
        foot_x = float(x)
        foot_y = float(y + 44)
        bbox = (x - 18, y - 58, x + 18, y + 44)

        cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 230, 255), -1)
        cv2.circle(frame, (int(foot_x), int(foot_y)), 5, (0, 0, 255), -1)
        writer.write(frame)

        rows.append(
            {
                "frame_index": frame_index,
                "time_sec": t,
                "track_id": 1,
                "bbox_x1": bbox[0],
                "bbox_y1": bbox[1],
                "bbox_x2": bbox[2],
                "bbox_y2": bbox[3],
                "bbox_center_x": x,
                "bbox_center_y": (bbox[1] + bbox[3]) / 2.0,
                "foot_x": foot_x,
                "foot_y": foot_y,
                "confidence": 1.0,
                "lost_flag": False,
                "event": "dummy",
            }
        )

    writer.release()
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    image_points = [[120.0, 80.0], [1160.0, 80.0], [1160.0, 640.0], [120.0, 640.0]]
    world_points = [[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]]
    h, _mask = cv2.findHomography(np.asarray(image_points, dtype=np.float32), np.asarray(world_points, dtype=np.float32))
    save_json(
        config_path,
        {
            "image_points": image_points,
            "world_points": world_points,
            "homography_matrix": h.astype(float).tolist(),
            "pitch_width_m": 105.0,
            "pitch_height_m": 68.0,
            "calibration_frame_index": 0,
        },
    )

    print(f"作成しました: {video_path}")
    print(f"作成しました: {csv_path}")
    print(f"作成しました: {config_path}")
    print("分析確認例:")
    print("  python analyze_track.py --csv data/output/dummy_track.csv --pitch-config config/dummy_pitch_config.json --output-dir data/output/dummy_analysis")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
