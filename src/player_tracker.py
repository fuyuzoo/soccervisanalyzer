from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from .core.player_identity import (
    bbox_size_similarity,
    create_target_profile,
    extract_bbox_color_features,
    color_similarity_from_features,
    masked_color_similarity_from_features,
    position_similarity,
)
from .core.role_classifier import classify_role
from .core.team_classifier import classify_team_from_features, normalize_team_label
from .player_detector import Detection
from .utils import AppError, bbox_center, bbox_iou, roi_to_xyxy, transform_points_homography


SAM_SCORE_WEIGHTS = {
    "masked_color": 0.75,
    "team": 0.25,
}


@dataclass
class ScoredCandidate:
    detection: Detection
    role_label: str
    role_score: float
    team_label: str
    team_score: float
    color_similarity: float
    position_similarity: float
    direction_similarity: float
    size_similarity: float
    target_score: float
    gate_pass: bool
    gate_reason: str = ""
    distance_px: float | None = None
    distance_m: float | None = None
    pitch_x_m: float | None = None
    pitch_y_m: float | None = None
    color_features: dict | None = None
    excluded_by_referee_filter: bool = False
    excluded_by_team_filter: bool = False
    excluded_by_gate: bool = False
    mask_available: bool = False
    mask_person_ratio: float | None = None
    mask_quality_score: float | None = None
    masked_color_similarity: float | None = None
    masked_team_label: str = ""
    masked_role_label: str = ""
    masked_role_score: float | None = None
    sam_model_type: str = ""
    sam_used: bool = False
    sam_mask: object | None = None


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
    role_label: str = ""
    role_score: float | None = None
    team_label: str = ""
    team_score: float | None = None
    color_similarity: float | None = None
    position_similarity: float | None = None
    direction_similarity: float | None = None
    size_similarity: float | None = None
    target_score: float | None = None
    gate_pass: bool | None = None
    gate_reason: str = ""
    tracker_name: str = ""
    imgsz: int | None = None
    conf_threshold: float | None = None
    iou_threshold: float | None = None
    mask_available: bool = False
    mask_person_ratio: float | None = None
    mask_quality_score: float | None = None
    masked_color_similarity: float | None = None
    masked_team_label: str = ""
    masked_role_label: str = ""
    masked_role_score: float | None = None
    sam_model_type: str = ""
    sam_used: bool = False

    @classmethod
    def from_detection(
        cls,
        frame_index: int,
        time_sec: float,
        detection: Detection,
        event: str = "",
        candidate: ScoredCandidate | None = None,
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
            role_label=candidate.role_label if candidate else "",
            role_score=candidate.role_score if candidate else None,
            team_label=candidate.team_label if candidate else "",
            team_score=candidate.team_score if candidate else None,
            color_similarity=candidate.color_similarity if candidate else None,
            position_similarity=candidate.position_similarity if candidate else None,
            direction_similarity=candidate.direction_similarity if candidate else None,
            size_similarity=candidate.size_similarity if candidate else None,
            target_score=candidate.target_score if candidate else None,
            gate_pass=candidate.gate_pass if candidate else None,
            gate_reason=candidate.gate_reason if candidate else "",
            mask_available=candidate.mask_available if candidate else False,
            mask_person_ratio=candidate.mask_person_ratio if candidate else None,
            mask_quality_score=candidate.mask_quality_score if candidate else None,
            masked_color_similarity=candidate.masked_color_similarity if candidate else None,
            masked_team_label=candidate.masked_team_label if candidate else "",
            masked_role_label=candidate.masked_role_label if candidate else "",
            masked_role_score=candidate.masked_role_score if candidate else None,
            sam_model_type=candidate.sam_model_type if candidate else "",
            sam_used=candidate.sam_used if candidate else False,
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
            role_label="",
            role_score=None,
            team_label="",
            team_score=None,
            color_similarity=None,
            position_similarity=None,
            direction_similarity=None,
            size_similarity=None,
            target_score=None,
            gate_pass=False,
            gate_reason=event,
            mask_available=False,
            sam_used=False,
        )


class TargetPlayerTracker:
    """対象選手プロファイルを使って、毎フレームの候補をスコアリングする。"""

    def __init__(
        self,
        fps: float,
        reid_max_lost_frames: int = 30,
        reid_max_distance_px: float = 140.0,
        referee_filter_enabled: bool = True,
        team_filter_enabled: bool = True,
        target_team: str = "team_a",
        max_pixel_jump: float | None = None,
        max_meter_jump: float | None = None,
        strict_target_lock: bool = False,
        min_target_score: float = 0.45,
        initial_roi_match_mode: str = "auto",
        initial_roi_max_distance_px: float | None = None,
        homography_matrix: list[list[float]] | None = None,
        sam_mask_provider=None,
        sam_weight: float = 0.0,
        sam_min_person_ratio: float = 0.45,
        sam_score_mode: str = "off",
    ) -> None:
        self.fps = fps
        self.reid_max_lost_frames = reid_max_lost_frames
        self.reid_max_distance_px = reid_max_distance_px
        self.referee_filter_enabled = referee_filter_enabled
        self.team_filter_enabled = team_filter_enabled
        self.target_team = normalize_team_label(target_team)
        self.max_pixel_jump = max_pixel_jump
        self.max_meter_jump = max_meter_jump
        self.strict_target_lock = strict_target_lock
        self.min_target_score = min_target_score
        self.initial_roi_match_mode = initial_roi_match_mode if initial_roi_match_mode in {"iou", "center", "nearest", "auto"} else "auto"
        self.initial_roi_max_distance_px = initial_roi_max_distance_px
        self.homography_matrix = homography_matrix
        self.sam_mask_provider = sam_mask_provider
        self.sam_weight = float(max(0.0, min(1.0, sam_weight)))
        self.sam_min_person_ratio = float(max(0.0, sam_min_person_ratio))
        self.sam_score_mode = sam_score_mode if sam_score_mode in {"off", "weak", "normal"} else "off"
        self.target_track_id: int | None = None
        self.last_foot: tuple[float, float] | None = None
        self.previous_foot: tuple[float, float] | None = None
        self.last_pitch_foot: tuple[float, float] | None = None
        self.last_bbox: tuple[float, float, float, float] | None = None
        self.lost_frames = 0
        self.reid_count = 0
        self.target_profile: dict | None = None
        self.last_candidates: list[ScoredCandidate] = []

    def _point_inside_bbox(self, point: tuple[float, float], bbox: tuple[float, float, float, float]) -> bool:
        x, y = point
        x1, y1, x2, y2 = bbox
        return x1 <= x <= x2 and y1 <= y <= y2

    def _select_initial_detection(
        self,
        detections: list[Detection],
        roi: tuple[int, int, int, int],
    ) -> tuple[Detection | None, dict]:
        roi_bbox = roi_to_xyxy(roi)
        roi_center = bbox_center(roi_bbox)
        max_distance = float(self.initial_roi_max_distance_px or 0.0)
        metrics = []
        for detection in detections:
            det_center = bbox_center(detection.bbox)
            distance = float(math.hypot(det_center[0] - roi_center[0], det_center[1] - roi_center[1]))
            iou_value = bbox_iou(detection.bbox, roi_bbox)
            roi_center_in_bbox = self._point_inside_bbox(roi_center, detection.bbox)
            bbox_center_in_roi = self._point_inside_bbox(det_center, roi_bbox)
            center_match = roi_center_in_bbox or bbox_center_in_roi
            distance_match = max_distance > 0.0 and distance <= max_distance
            mode = self.initial_roi_match_mode
            if mode == "iou":
                valid = iou_value > 0.0
                score = (iou_value, -distance)
            elif mode == "center":
                valid = center_match or iou_value > 0.0
                score = (1.0 if center_match else 0.0, iou_value, -distance)
            elif mode == "nearest":
                valid = distance_match
                score = (-distance, iou_value)
            else:
                valid = iou_value > 0.0 or center_match or distance_match
                score = (1.0 if iou_value > 0.0 else 0.0, 1.0 if center_match else 0.0, 1.0 if distance_match else 0.0, iou_value, -distance)
            metrics.append(
                {
                    "detection": detection,
                    "valid": valid,
                    "score": score,
                    "iou": iou_value,
                    "distance_px": distance,
                    "roi_center_in_bbox": roi_center_in_bbox,
                    "bbox_center_in_roi": bbox_center_in_roi,
                }
            )
        valid_metrics = [item for item in metrics if item["valid"]]
        if not valid_metrics:
            return None, {"roi_bbox": roi_bbox, "metrics": metrics}
        best = max(valid_metrics, key=lambda item: item["score"])
        return best["detection"], {"roi_bbox": roi_bbox, "metrics": metrics, "best": best}

    def initialize(
        self,
        frame,
        frame_index: int,
        detections: list[Detection],
        roi: tuple[int, int, int, int],
        target_profile_override: dict | None = None,
    ) -> Detection:
        if not detections:
            raise AppError(
                "最初のフレームで人物を検出できませんでした。\n"
                "開始フレーム、ROI、--conf の値、または動画の明るさを確認してください。"
            )
        best, match_debug = self._select_initial_detection(detections, roi)
        if best is None:
            best_distance = None
            metrics = match_debug.get("metrics", [])
            if metrics:
                best_distance = min(float(item["distance_px"]) for item in metrics)
            detail = f"mode={self.initial_roi_match_mode}, max_distance_px={self.initial_roi_max_distance_px}, nearest_distance_px={best_distance}"
            raise AppError(
                "No person detection matched the selected ROI.\n"
                "Check ROI coordinates, start frame, --conf, --imgsz, and model.\n"
                f"Initial ROI matching detail: {detail}"
            )
        self.target_track_id = best.track_id
        self.last_foot = best.foot
        self.last_bbox = best.bbox
        self.last_pitch_foot = self.pitch_point(best.foot)
        self.lost_frames = 0
        if target_profile_override:
            self.target_profile = deepcopy(target_profile_override)
        else:
            sam_result = self.extract_sam_features(frame, frame_index, best, force=True)
            self.target_profile = create_target_profile(
                frame,
                best.bbox,
                frame_index,
                sam_features=sam_result.features if sam_result and sam_result.mask_available else None,
            )
        self.target_profile["target_team"] = self.target_team
        self.last_candidates = self.score_candidates(frame, detections, frame_index, ignore_referee_filter=True)
        return best

    def update(self, frame, frame_index: int, detections: list[Detection]) -> TrackRecord:
        time_sec = frame_index / self.fps
        if self.target_track_id is None:
            raise AppError("対象選手が初期化されていません。")

        candidates = self.score_candidates(frame, detections, frame_index)
        self.last_candidates = candidates
        selectable = [candidate for candidate in candidates if not candidate.excluded_by_referee_filter]
        if selectable:
            best = max(selectable, key=lambda candidate: candidate.target_score)
            required_score = self.min_target_score
            if best.detection.track_id != self.target_track_id and self.lost_frames > self.reid_max_lost_frames:
                required_score = max(required_score, 0.45)
            if best.target_score >= required_score:
                old_id = self.target_track_id
                event = ""
                if best.detection.track_id != old_id:
                    self.target_track_id = best.detection.track_id
                    self.reid_count += 1
                    event = f"re_id:{old_id}->{best.detection.track_id}"
                self.previous_foot = self.last_foot
                self.last_foot = best.detection.foot
                self.last_pitch_foot = self.pitch_point(best.detection.foot)
                self.last_bbox = best.detection.bbox
                self.lost_frames = 0
                return TrackRecord.from_detection(frame_index, time_sec, best.detection, event=event, candidate=best)

        self.lost_frames += 1
        return TrackRecord.lost(frame_index, time_sec, self.target_track_id, event="lost_low_confidence")

    def score_candidates(
        self,
        frame,
        detections: list[Detection],
        frame_index: int,
        ignore_referee_filter: bool = False,
    ) -> list[ScoredCandidate]:
        scored: list[ScoredCandidate] = []
        for detection in detections:
            sam_result = self.extract_sam_features(frame, frame_index, detection)
            sam_reliable = self.is_sam_reliable(sam_result)
            sam_mask = sam_result.mask if sam_reliable else None
            role = classify_role(frame, detection.bbox)
            masked_role = classify_role(frame, detection.bbox, mask=sam_mask) if sam_mask is not None else role
            use_sam_for_decision = self.sam_score_mode in {"weak", "normal"} and self.sam_weight > 0.0
            use_sam_for_classification = self.sam_score_mode == "normal" and self.sam_weight > 0.0
            effective_role = masked_role if (use_sam_for_classification and sam_mask is not None) else role
            is_referee = effective_role.label == "referee"
            color_features = extract_bbox_color_features(frame, detection.bbox)
            if sam_result and sam_result.features:
                color_features.update(sam_result.features)
            team = classify_team_from_features(color_features, self.target_profile, self.target_team, effective_role.label)
            masked_team = classify_team_from_features(
                color_features,
                self.target_profile,
                self.target_team,
                effective_role.label,
                prefer_mask=True,
            ) if sam_reliable and color_features.get("mask_available") else team
            effective_team = masked_team if (use_sam_for_classification and sam_reliable and color_features.get("mask_available")) else team
            gate_pass, gate_reason, distance_px, distance_m, pitch_point = self.evaluate_gate(detection)
            excluded_by_referee = bool(is_referee and self.referee_filter_enabled and not ignore_referee_filter)
            excluded_by_team = bool(
                self.team_filter_enabled
                and not ignore_referee_filter
                and effective_team.label != self.target_team
            )
            excluded_by_gate = bool(
                not ignore_referee_filter
                and not gate_pass
                and (self.strict_target_lock or detection.track_id != self.target_track_id)
            )
            same_id = 1.0 if detection.track_id == self.target_track_id else 0.0
            color_score = color_similarity_from_features(color_features, self.target_profile)
            masked_color_score = masked_color_similarity_from_features(color_features, self.target_profile)
            position_score = position_similarity(self.last_foot, detection.foot, self.reid_max_distance_px)
            direction_score = self.direction_similarity(detection.foot)
            size_score = bbox_size_similarity(detection.bbox, self.target_profile)
            non_referee_score = 0.0 if is_referee else 1.0
            team_score = 1.0 if effective_team.label == self.target_team else (0.25 if effective_team.label == "unknown" else 0.0)
            base_score = (
                same_id * 0.22
                + team_score * 0.25
                + position_score * 0.25
                + direction_score * 0.10
                + size_score * 0.07
                + color_score * 0.06
                + non_referee_score * 0.05
            )
            target_score = base_score
            if masked_color_score is not None and sam_reliable and use_sam_for_decision:
                mask_quality = float(sam_result.mask_quality_score or 0.0)
                mask_ratio_score = self.mask_ratio_score(float(sam_result.mask_person_ratio or 0.0))
                sam_trust = float(max(0.0, min(1.0, mask_quality * mask_ratio_score)))
                masked_team_score = 1.0 if masked_team.label == self.target_team else (0.25 if masked_team.label == "unknown" else 0.0)
                sam_signal = (
                    masked_color_score * SAM_SCORE_WEIGHTS["masked_color"]
                    + masked_team_score * SAM_SCORE_WEIGHTS["team"]
                )
                # SAM特徴が悪い場合は減点せず使わない。weak/normalとも従来スコアを下げない。
                target_score = base_score + self.sam_weight * sam_trust * max(0.0, sam_signal - base_score)
                target_score = min(1.0, target_score)
            if not gate_pass:
                target_score *= 0.25
            if excluded_by_referee or excluded_by_team or excluded_by_gate:
                target_score = 0.0
            scored.append(
                ScoredCandidate(
                    detection=detection,
                    role_label=effective_role.label,
                    role_score=effective_role.score,
                    team_label=effective_team.label,
                    team_score=effective_team.score,
                    color_similarity=float(color_score),
                    position_similarity=float(position_score),
                    direction_similarity=float(direction_score),
                    size_similarity=float(size_score),
                    target_score=float(target_score),
                    gate_pass=gate_pass,
                    gate_reason=gate_reason,
                    distance_px=distance_px,
                    distance_m=distance_m,
                    pitch_x_m=pitch_point[0] if pitch_point else None,
                    pitch_y_m=pitch_point[1] if pitch_point else None,
                    color_features=color_features,
                    excluded_by_referee_filter=excluded_by_referee,
                    excluded_by_team_filter=excluded_by_team,
                    excluded_by_gate=excluded_by_gate,
                    mask_available=bool((sam_result and sam_result.mask_available) or False),
                    mask_person_ratio=sam_result.mask_person_ratio if sam_result else None,
                    mask_quality_score=sam_result.mask_quality_score if sam_result else None,
                    masked_color_similarity=float(masked_color_score) if masked_color_score is not None else None,
                    masked_team_label=masked_team.label if sam_reliable and color_features.get("mask_available") else "",
                    masked_role_label=masked_role.label if sam_mask is not None else "",
                    masked_role_score=masked_role.score if sam_mask is not None else None,
                    sam_model_type=sam_result.sam_model_type if sam_result else "",
                    sam_used=bool((sam_result and sam_result.sam_used) or False),
                    sam_mask=sam_result.mask if sam_result else None,
                )
            )
        return scored

    def extract_sam_features(self, frame, frame_index: int, detection: Detection, force: bool = False):
        if self.sam_mask_provider is None:
            return None
        return self.sam_mask_provider.extract_for_detection(frame, frame_index, detection, force=force)

    @staticmethod
    def mask_ratio_score(mask_person_ratio: float) -> float:
        if mask_person_ratio <= 0:
            return 0.0
        if mask_person_ratio < 0.18:
            return float(max(0.0, mask_person_ratio / 0.18) * 0.55)
        if mask_person_ratio > 0.92:
            return 0.75
        return 1.0

    def is_sam_reliable(self, sam_result) -> bool:
        if sam_result is None or not sam_result.mask_available:
            return False
        if sam_result.mask_quality_score is None or float(sam_result.mask_quality_score) < 0.60:
            return False
        if float(sam_result.mask_person_ratio or 0.0) < self.sam_min_person_ratio:
            return False
        return True

    def evaluate_gate(self, detection: Detection) -> tuple[bool, str, float | None, float | None, tuple[float, float] | None]:
        current_foot = detection.foot
        pitch_point = self.pitch_point(current_foot)
        reasons: list[str] = []
        distance_px = None
        distance_m = None
        if self.last_foot is not None and self.max_pixel_jump and self.max_pixel_jump > 0:
            distance_px = float(math.hypot(current_foot[0] - self.last_foot[0], current_foot[1] - self.last_foot[1]))
            if distance_px > self.max_pixel_jump:
                reasons.append(f"pixel_jump:{distance_px:.1f}>{self.max_pixel_jump:.1f}")
        if self.last_pitch_foot is not None and pitch_point is not None and self.max_meter_jump and self.max_meter_jump > 0:
            distance_m = float(math.hypot(pitch_point[0] - self.last_pitch_foot[0], pitch_point[1] - self.last_pitch_foot[1]))
            if distance_m > self.max_meter_jump:
                reasons.append(f"meter_jump:{distance_m:.2f}>{self.max_meter_jump:.2f}")
        return len(reasons) == 0, "ok" if not reasons else ";".join(reasons), distance_px, distance_m, pitch_point

    def direction_similarity(self, current_foot: tuple[float, float]) -> float:
        if self.previous_foot is None or self.last_foot is None:
            return 0.5
        prev_vec = (self.last_foot[0] - self.previous_foot[0], self.last_foot[1] - self.previous_foot[1])
        next_vec = (current_foot[0] - self.last_foot[0], current_foot[1] - self.last_foot[1])
        prev_norm = math.hypot(prev_vec[0], prev_vec[1])
        next_norm = math.hypot(next_vec[0], next_vec[1])
        if prev_norm < 1.0 or next_norm < 1.0:
            return 0.5
        cosine = (prev_vec[0] * next_vec[0] + prev_vec[1] * next_vec[1]) / (prev_norm * next_norm)
        return float(max(0.0, min(1.0, (cosine + 1.0) / 2.0)))

    def pitch_point(self, foot: tuple[float, float] | None) -> tuple[float, float] | None:
        if foot is None or self.homography_matrix is None:
            return None
        try:
            transformed = transform_points_homography(np.asarray([foot], dtype=np.float32), self.homography_matrix)
        except Exception:
            return None
        if transformed.size == 0:
            return None
        return float(transformed[0][0]), float(transformed[0][1])
