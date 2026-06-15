from __future__ import annotations

from dataclasses import dataclass

from .player_detector import Detection
from .utils import AppError, bbox_center, bbox_iou, point_distance, roi_to_xyxy


@dataclass
class TrackRecord:
    frame_index: int
    time_sec: float
    track_id: int | None
    bbox_x1: float | None
    bbox_y1: float | None
    bbox_x2: float | None
    bbox_y2: float | None
    bbox_center_x: float | None
    bbox_center_y: float | None
    foot_x: float | None
    foot_y: float | None
    confidence: float | None
    lost_flag: bool
    event: str = ""

    @classmethod
    def from_detection(
        cls,
        frame_index: int,
        time_sec: float,
        detection: Detection,
        event: str = "",
    ) -> "TrackRecord":
        x1, y1, x2, y2 = detection.bbox
        cx, cy = bbox_center(detection.bbox)
        fx, fy = detection.foot
        return cls(
            frame_index=frame_index,
            time_sec=time_sec,
            track_id=detection.track_id,
            bbox_x1=x1,
            bbox_y1=y1,
            bbox_x2=x2,
            bbox_y2=y2,
            bbox_center_x=cx,
            bbox_center_y=cy,
            foot_x=fx,
            foot_y=fy,
            confidence=detection.confidence,
            lost_flag=False,
            event=event,
        )

    @classmethod
    def lost(cls, frame_index: int, time_sec: float, track_id: int | None, event: str = "lost") -> "TrackRecord":
        return cls(
            frame_index=frame_index,
            time_sec=time_sec,
            track_id=track_id,
            bbox_x1=None,
            bbox_y1=None,
            bbox_x2=None,
            bbox_y2=None,
            bbox_center_x=None,
            bbox_center_y=None,
            foot_x=None,
            foot_y=None,
            confidence=None,
            lost_flag=True,
            event=event,
        )


class TargetPlayerTracker:
    """初期ROIで対象track_idを決め、その後は同じIDを追う。"""

    def __init__(
        self,
        fps: float,
        reid_max_lost_frames: int = 30,
        reid_max_distance_px: float = 140.0,
    ) -> None:
        self.fps = fps
        self.reid_max_lost_frames = reid_max_lost_frames
        self.reid_max_distance_px = reid_max_distance_px
        self.target_track_id: int | None = None
        self.last_foot: tuple[float, float] | None = None
        self.lost_frames = 0
        self.reid_count = 0

    def initialize(self, detections: list[Detection], roi: tuple[int, int, int, int]) -> Detection:
        if not detections:
            raise AppError(
                "最初のフレームで人物を検出できませんでした。\n"
                "開始フレーム、ROI、--conf の値、または動画の明るさを確認してください。"
            )
        roi_bbox = roi_to_xyxy(roi)
        best = max(detections, key=lambda det: bbox_iou(det.bbox, roi_bbox))
        best_iou = bbox_iou(best.bbox, roi_bbox)
        if best_iou <= 0.0:
            raise AppError(
                "選択したROIと重なる人物検出がありませんでした。\n"
                "対象選手全体を囲むように選択し直すか、--conf を少し下げてください。"
            )
        self.target_track_id = best.track_id
        self.last_foot = best.foot
        self.lost_frames = 0
        return best

    def update(self, frame_index: int, detections: list[Detection]) -> TrackRecord:
        time_sec = frame_index / self.fps
        if self.target_track_id is None:
            raise AppError("対象選手が初期化されていません。")

        same_id = [det for det in detections if det.track_id == self.target_track_id]
        if same_id:
            detection = same_id[0]
            self.last_foot = detection.foot
            self.lost_frames = 0
            return TrackRecord.from_detection(frame_index, time_sec, detection)

        # IDが変わった場合の最低限の再同定。近すぎる人物だけを採用し、誤復帰を抑える。
        if detections and self.last_foot is not None and self.lost_frames <= self.reid_max_lost_frames:
            candidate = min(detections, key=lambda det: point_distance(self.last_foot, det.foot))
            distance = point_distance(self.last_foot, candidate.foot)
            if distance <= self.reid_max_distance_px:
                old_id = self.target_track_id
                self.target_track_id = candidate.track_id
                self.last_foot = candidate.foot
                self.lost_frames = 0
                self.reid_count += 1
                return TrackRecord.from_detection(
                    frame_index,
                    time_sec,
                    candidate,
                    event=f"re_id:{old_id}->{candidate.track_id}",
                )

        self.lost_frames += 1
        return TrackRecord.lost(frame_index, time_sec, self.target_track_id)
