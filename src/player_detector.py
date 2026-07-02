from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .utils import AppError, bbox_foot, print_info


@dataclass
class Detection:
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float

    @property
    def foot(self) -> tuple[float, float]:
        return bbox_foot(self.bbox)


class YoloPersonDetector:
    """Ultralytics YOLOのtrack機能でpersonクラスだけを追跡する薄いラッパー。"""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf: float = 0.25,
        imgsz: int = 1280,
        iou: float = 0.7,
        device: str = "auto",
        tracker_config: str = "bytetrack.yaml",
    ) -> None:
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self.iou = iou
        self.device = self._resolve_device(device)
        self.tracker_config = tracker_config

        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise AppError(
                "ultralytics YOLOを読み込めませんでした。READMEの手順で依存関係をインストールしてください。\n"
                "PowerShell例: pip install -r requirements.txt"
            ) from exc

        try:
            self.model: Any = YOLO(model_path)
        except Exception as exc:
            raise AppError(
                f"YOLOモデルを読み込めませんでした: {model_path}\n"
                "初回はモデルのダウンロードが必要です。ネットワーク接続、またはローカルの .pt ファイル指定を確認してください。"
            ) from exc

        print_info(f"YOLOモデルを読み込みました: {model_path}")
        print_info(f"推論デバイス: {self.device}")
        print_info(f"tracker: {self.tracker_config} / imgsz={self.imgsz} / conf={self.conf} / iou={self.iou}")

    def track_frame(self, frame) -> list[Detection]:
        try:
            results = self.model.track(
                source=frame,
                persist=True,
                tracker=self.tracker_config,
                classes=[0],
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            raise AppError(
                "YOLOの推論中にエラーが発生しました。\n"
                "GPU指定で失敗した場合は --device cpu を指定して再実行してください。"
            ) from exc

        if not results:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or boxes.id is None:
            return []

        detections: list[Detection] = []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        for bbox, score, track_id in zip(xyxy, confs, ids):
            detections.append(
                Detection(
                    track_id=int(track_id),
                    bbox=tuple(float(v) for v in bbox),
                    confidence=float(score),
                )
            )
        return detections

    def _resolve_device(self, requested: str) -> str | int:
        normalized = str(requested).strip().lower()
        if normalized.isdigit():
            return int(normalized)
        if normalized == "cpu":
            return "cpu"
        if normalized in {"cuda", "gpu"}:
            try:
                import torch

                if torch.cuda.is_available():
                    return 0
            except Exception:
                pass
            print_info("--device cuda が指定されましたがCUDAを利用できないためCPUで実行します。")
            return "cpu"
        if normalized != "auto":
            return requested
        try:
            import torch

            if torch.cuda.is_available():
                return 0
        except Exception:
            pass
        print_info("GPU/CUDAが利用できないためCPUで実行します。")
        return "cpu"
