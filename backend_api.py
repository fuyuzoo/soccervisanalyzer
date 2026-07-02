from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from backend_jobs import JobManager
from src.backend.api_helpers import (
    frame_result,
    frame_summary as build_frame_summary,
    generate_overlay,
    load_reid_report,
    project_paths as backend_project_paths,
    sanitize_json,
    standard_response,
)
from src.backend.tracklet_service import (
    build_tracklet_summary,
    get_or_build_contact_sheet,
    get_tracklet,
    get_tracklet_crops,
    load_or_build_tracklet_summary,
)
from src.backend.identity_store import (
    assign_tracklet,
    create_identity,
    load_identity_store,
    load_selected_players,
    merge_tracklets,
    save_selected_players,
    split_tracklet,
    unassign_tracklet,
    upsert_identity,
)
from src.project.project_io import get_project_paths, load_project, resolve_project_path
from src.utils import AppError, configure_utf8_stdio, load_json

PROJECT_ROOT = Path(__file__).resolve().parent


def python_executable() -> str:
    venv_python = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def api_response(
    success: bool,
    message: str = "",
    data: Any = None,
    error: str | dict[str, Any] | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    if job_id:
        if isinstance(data, dict):
            data = dict(data)
            data.setdefault("job_id", job_id)
        else:
            data = {"job_id": job_id, "job": data}
    return standard_response(success=success, message=message, data=data, error=error)

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Soccer analysis backend API for C# frontend integration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn reload")
    return parser


def command_base(script_name: str) -> list[str]:
    return [python_executable(), script_name]


def add_optional(command: list[str], option: str, value: Any) -> None:
    if value is None or value == "":
        return
    command.extend([option, str(value)])


def add_bool_flag(command: list[str], enabled: Any, true_flag: str, false_flag: str | None = None) -> None:
    if enabled is None:
        return
    if bool(enabled):
        command.append(true_flag)
    elif false_flag:
        command.append(false_flag)


def load_project_summary(project_json: Path) -> dict[str, Any]:
    project = load_json(project_json)
    return {
        "project_name": project.get("project_name") or project_json.parent.name,
        "project_dir": str(project_json.parent),
        "video_path": project.get("video_path"),
        "video_alias": project.get("video_alias"),
        "resolution": project.get("video_resolution") or f"{project.get('frame_width')}x{project.get('frame_height')}",
        "fps": project.get("fps"),
        "total_frames": project.get("total_frames"),
        "duration_sec": project.get("duration_sec"),
        "is_high_resolution_video": project.get("is_high_resolution_video"),
        "runs": sorted((project.get("runs") or {}).keys()),
    }


def list_output_files(project_ref: str, run_name: str | None = None) -> dict[str, Any]:
    project, project_dir = load_project(project_ref)
    paths = get_project_paths(project_dir, run_name=run_name)
    outputs_dir = paths["outputs_dir"]
    files: list[dict[str, Any]] = []
    if outputs_dir.exists():
        for path in sorted(item for item in outputs_dir.rglob("*") if item.is_file()):
            stat = path.stat()
            files.append(
                {
                    "path": str(path),
                    "relative_path": str(path.relative_to(outputs_dir)),
                    "name": path.name,
                    "suffix": path.suffix.lower(),
                    "size_bytes": stat.st_size,
                    "modified_at": stat.st_mtime,
                }
            )
    return {
        "project_name": project.get("project_name") or Path(project_dir).name,
        "project_dir": str(project_dir),
        "run_name": run_name,
        "outputs_dir": str(outputs_dir),
        "files": files,
    }


def create_app():
    try:
        from fastapi import Body, FastAPI, Query
        from fastapi.responses import FileResponse
        from fastapi.middleware.cors import CORSMiddleware
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "FastAPI is not installed. Install backend dependencies with: python -m pip install -r requirements-backend.txt"
        ) from exc

    app = FastAPI(
        title="Soccer Analysis Backend API",
        description="HTTP API wrapper around the existing soccer analysis CLI tools.",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost", "http://127.0.0.1", "*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    jobs = JobManager(PROJECT_ROOT / "logs" / "backend_jobs")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return api_response(
            True,
            "Backend is healthy.",
            {
                "project_root": str(PROJECT_ROOT),
                "python": python_executable(),
                "docs": "/docs",
            },
        )

    @app.get("/projects")
    def projects() -> dict[str, Any]:
        projects_dir = PROJECT_ROOT / "projects"
        result = []
        if projects_dir.exists():
            for project_json in sorted(projects_dir.glob("*/project.json")):
                try:
                    result.append(load_project_summary(project_json))
                except Exception as exc:
                    result.append({"project_dir": str(project_json.parent), "error": str(exc)})
        return api_response(True, "Projects loaded.", {"projects": result})

    @app.post("/projects/create")
    def projects_create(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        name = payload.get("name")
        video = payload.get("video")
        if not name or not video:
            return api_response(False, "name and video are required.", error="missing_required_fields")
        command = command_base("create_project.py") + ["--name", str(name), "--video", str(video)]
        if payload.get("copy_video"):
            command.append("--copy-video")
        for key, option in [
            ("video_alias", "--video-alias"),
            ("model", "--model"),
            ("device", "--device"),
            ("tracker", "--tracker"),
            ("imgsz", "--imgsz"),
            ("conf", "--conf"),
            ("iou", "--iou"),
            ("target_team", "--target-team"),
            ("min_target_score", "--min-target-score"),
            ("max_pixel_jump", "--max-pixel-jump"),
            ("max_meter_jump", "--max-meter-jump"),
        ]:
            add_optional(command, option, payload.get(key))
        add_bool_flag(command, payload.get("strict_target_lock"), "--strict-target-lock")
        if payload.get("disable_referee_filter"):
            command.append("--disable-referee-filter")
        if payload.get("disable_team_filter"):
            command.append("--disable-team-filter")
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="projects/create", metadata={"project_name": name})
        return api_response(True, "Project creation job started.", jobs.job_to_dict(job), job_id=job.job_id)

    @app.post("/project/open")
    def project_open(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project") or payload.get("project_ref")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        try:
            project, project_dir = load_project(project_ref)
            return api_response(True, "Project loaded.", {"project_dir": str(project_dir), "project": project})
        except AppError as exc:
            return api_response(False, "Project could not be loaded.", error=str(exc))

    @app.post("/run/tracking")
    def run_tracking(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        target_profile = payload.get("target_profile")
        if not target_profile and not payload.get("allow_interactive_roi", False):
            return api_response(
                False,
                "Tracking over HTTP requires target_profile, or set allow_interactive_roi=true to allow OpenCV ROI selection.",
                error="target_profile_required",
            )
        command = command_base("run_tracker.py") + ["--project", str(project_ref)]
        for key, option in [
            ("run_name", "--run-name"),
            ("preset", "--preset"),
            ("preset_file", "--preset-file"),
            ("target_profile", "--target-profile"),
            ("model", "--model"),
            ("device", "--device"),
            ("tracker", "--tracker"),
            ("imgsz", "--imgsz"),
            ("conf", "--conf"),
            ("iou", "--iou"),
            ("start_frame", "--start-frame"),
            ("max_frames", "--max-frames"),
            ("target_team", "--target-team"),
            ("min_target_score", "--min-target-score"),
            ("max_pixel_jump", "--max-pixel-jump"),
            ("max_meter_jump", "--max-meter-jump"),
            ("initial_roi_match_mode", "--initial-roi-match-mode"),
            ("initial_roi_max_distance_px", "--initial-roi-max-distance-px"),
        ]:
            add_optional(command, option, payload.get(key))
        if payload.get("no_preview", True):
            command.append("--no-preview")
        add_bool_flag(command, payload.get("strict_target_lock"), "--strict-target-lock", "--no-strict-target-lock")
        add_bool_flag(command, payload.get("save_debug_frames"), "--save-debug-frames", "--disable-debug-frames")
        if payload.get("disable_referee_filter"):
            command.append("--disable-referee-filter")
        if payload.get("disable_team_filter"):
            command.append("--disable-team-filter")
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="run/tracking", metadata={"project": project_ref, "run_name": payload.get("run_name"), "max_frames": payload.get("max_frames")})
        return api_response(True, "Tracking job started.", jobs.job_to_dict(job), job_id=job.job_id)

    @app.post("/run/analyze")
    def run_analyze(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        command = command_base("analyze_track.py") + ["--project", str(project_ref)]
        add_optional(command, "--run-name", payload.get("run_name"))
        for key, option in [
            ("smoothing_window", "--smoothing-window"),
            ("max_speed_km_h", "--max-speed-km-h"),
            ("sprint_speed_km_h", "--sprint-speed-km-h"),
            ("sprint_min_duration_sec", "--sprint-min-duration-sec"),
        ]:
            add_optional(command, option, payload.get(key))
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="run/analyze", metadata={"project": project_ref, "run_name": payload.get("run_name"), "max_frames": payload.get("max_frames")})
        return api_response(True, "Analyze job started.", jobs.job_to_dict(job), job_id=job.job_id)

    @app.post("/run/validate")
    def run_validate(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        command = command_base("validate_analysis.py") + ["--project", str(project_ref)]
        add_optional(command, "--run-name", payload.get("run_name"))
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="run/validate", metadata={"project": project_ref, "run_name": payload.get("run_name"), "max_frames": payload.get("max_frames")})
        return api_response(True, "Validation job started.", jobs.job_to_dict(job), job_id=job.job_id)

    @app.post("/run/match-analysis")
    def run_match_analysis(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        command = command_base("analyze_match.py") + ["--project", str(project_ref)]
        add_optional(command, "--run-name", payload.get("run_name"))
        add_optional(command, "--max-possession-distance-m", payload.get("max_possession_distance_m"))
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="run/match-analysis", metadata={"project": project_ref, "run_name": payload.get("run_name"), "max_frames": payload.get("max_frames")})
        return api_response(True, "Match analysis job started.", jobs.job_to_dict(job), job_id=job.job_id)

    @app.get("/run/status")
    def run_status(job_id: str = Query(...), include_logs: bool = Query(False)) -> dict[str, Any]:
        data = jobs.get_job_dict(job_id, include_logs=include_logs)
        if data is None:
            return api_response(False, "Job not found.", error="job_not_found", job_id=job_id)
        return api_response(True, "Job loaded.", data=data, job_id=job_id)

    @app.get("/jobs")
    def list_jobs(limit: int = Query(100)) -> dict[str, Any]:
        return api_response(True, "Jobs loaded.", {"jobs": [jobs.job_to_dict(job) for job in jobs.list_jobs(limit=limit)]})


    @app.get("/jobs/{job_id}")
    def get_job(job_id: str, include_logs: bool = Query(False)) -> dict[str, Any]:
        data = jobs.get_job_dict(job_id, include_logs=include_logs)
        if data is None:
            return api_response(False, "Job not found.", error={"code": "job_not_found", "detail": job_id, "hint": "job_idを確認してください。"})
        return api_response(True, "Job loaded.", data=data)

    @app.get("/jobs/{job_id}/log")
    def get_job_log(job_id: str, max_lines: int = Query(100)) -> dict[str, Any]:
        lines = jobs.get_job_log(job_id, max_lines=max(1, min(1000, int(max_lines))))
        if lines is None:
            return api_response(False, "Job not found.", error={"code": "job_not_found", "detail": job_id, "hint": "job_idを確認してください。"})
        return api_response(True, "Job log loaded.", {"job_id": job_id, "lines": lines, "line_count": len(lines)})

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        ok = jobs.cancel_job(job_id)
        if not ok:
            return api_response(False, "Job not found.", error={"code": "job_not_found", "detail": job_id, "hint": "job_idを確認してください。"})
        data = jobs.get_job_dict(job_id, include_logs=True)
        return api_response(True, "Job cancel requested.", data=data)

    @app.get("/outputs/list")
    def outputs_list(project: str = Query(...), run_name: str | None = Query(None)) -> dict[str, Any]:
        try:
            return api_response(True, "Outputs loaded.", list_output_files(project, run_name=run_name))
        except AppError as exc:
            return api_response(False, "Outputs could not be listed.", error=str(exc))

    @app.post("/outputs/list")
    def outputs_list_post(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        try:
            return api_response(True, "Outputs loaded.", list_output_files(str(project_ref), run_name=payload.get("run_name")))
        except AppError as exc:
            return api_response(False, "Outputs could not be listed.", error=str(exc))

    @app.get("/runs/{run_name}/frames/{frame_index}/detections")
    def frame_detections(run_name: str, frame_index: int, project: str = Query(...)) -> dict[str, Any]:
        try:
            return api_response(True, "Frame detections loaded.", frame_result(project, run_name, frame_index))
        except Exception as exc:
            return api_response(False, "Frame detections could not be loaded.", error=str(exc))

    @app.get("/runs/{run_name}/frames/{frame_index}/summary")
    def frame_summary_endpoint(run_name: str, frame_index: int, project: str = Query(...)) -> dict[str, Any]:
        try:
            return api_response(True, "Frame summary loaded.", build_frame_summary(project, run_name, frame_index))
        except Exception as exc:
            return api_response(False, "Frame summary could not be loaded.", error=str(exc))

    @app.get("/runs/{run_name}/frames/{frame_index}/overlay")
    def frame_overlay(run_name: str, frame_index: int, project: str = Query(...), return_path: bool = Query(False)):
        try:
            path = generate_overlay(project, run_name, frame_index)
            if return_path:
                return api_response(True, "Frame overlay generated.", {"path": str(path)})
            return FileResponse(path, media_type="image/jpeg", filename=path.name)
        except Exception as exc:
            return api_response(False, "Frame overlay could not be generated.", error=str(exc))

    @app.get("/runs/{run_name}/identities")
    def identities_get(run_name: str, project: str = Query(...)) -> dict[str, Any]:
        try:
            _, _, paths = backend_project_paths(project, run_name)
            return api_response(True, "Identities loaded.", load_identity_store(paths["cache_dir"]))
        except Exception as exc:
            return api_response(False, "Identities could not be loaded.", error=str(exc))

    @app.post("/runs/{run_name}/identities/create")
    def identities_create(run_name: str, payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            project_ref = payload.get("project")
            if not project_ref:
                return api_response(False, "project is required.", error="missing_project")
            _, _, paths = backend_project_paths(project_ref, run_name)
            identity = create_identity(
                paths["cache_dir"],
                payload.get("player_name"),
                payload.get("jersey_number"),
                payload.get("team_label"),
                payload.get("role_label"),
                payload.get("notes"),
                payload.get("identity_id"),
            )
            return api_response(True, "Identity created.", identity)
        except Exception as exc:
            return api_response(False, "Identity could not be created.", error=str(exc))


    @app.get("/runs/{run_name}/tracklets")
    def tracklets_list(run_name: str, project: str = Query(...), rebuild: bool = Query(False)) -> dict[str, Any]:
        try:
            summary = build_tracklet_summary(project, run_name=run_name, generate_images=False, force=True) if rebuild else load_or_build_tracklet_summary(project, run_name=run_name, generate_images=False)
            return api_response(True, "Tracklets loaded.", summary)
        except Exception as exc:
            return api_response(False, "Tracklets could not be loaded.", error=str(exc))

    @app.get("/runs/{run_name}/tracklets/contact-sheet")
    def tracklets_contact_sheet(
        run_name: str,
        project: str = Query(...),
        return_path: bool = Query(True),
        crop_count: int = Query(5),
        force: bool = Query(False),
    ):
        try:
            path = get_or_build_contact_sheet(project, run_name=run_name, crop_count=max(1, int(crop_count)), force=bool(force))
            if path is None:
                return api_response(False, "Contact sheet could not be generated.", error={"code": "contact_sheet_empty", "detail": "No tracklet crops are available.", "hint": "Run build_tracklet_summary.py or check all_tracks.csv/video_path."})
            if return_path:
                return api_response(True, "Tracklet contact sheet generated.", {"path": str(path)})
            return FileResponse(path, media_type="image/png", filename=path.name)
        except Exception as exc:
            return api_response(False, "Tracklet contact sheet could not be generated.", error=str(exc))

    @app.get("/runs/{run_name}/tracklets/{track_id}/crops")
    def tracklet_crops(
        run_name: str,
        track_id: int,
        project: str = Query(...),
        crop_count: int = Query(5),
        force: bool = Query(False),
    ) -> dict[str, Any]:
        try:
            crops = get_tracklet_crops(project, run_name=run_name, track_id=int(track_id), crop_count=max(1, int(crop_count)), force=bool(force))
            return api_response(True, "Tracklet crops loaded.", {"track_id": int(track_id), "crops": crops})
        except Exception as exc:
            return api_response(False, "Tracklet crops could not be loaded.", error=str(exc))

    @app.get("/runs/{run_name}/tracklets/{track_id}")
    def tracklet_detail(run_name: str, track_id: int, project: str = Query(...)) -> dict[str, Any]:
        try:
            summary = load_or_build_tracklet_summary(project, run_name=run_name, generate_images=False)
            item = get_tracklet(summary, int(track_id))
            if item is None:
                return api_response(False, "Tracklet not found.", error={"code": "tracklet_not_found", "detail": str(track_id), "hint": "track_idとrun_nameを確認してください。"})
            return api_response(True, "Tracklet loaded.", item)
        except Exception as exc:
            return api_response(False, "Tracklet could not be loaded.", error=str(exc))

    @app.post("/runs/{run_name}/tracklets/assign")
    def tracklets_assign(run_name: str, payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            project_ref = payload.get("project")
            if not project_ref:
                return api_response(False, "project is required.", error="missing_project")
            _, _, paths = backend_project_paths(project_ref, run_name)
            if payload.get("identity"):
                identity = upsert_identity(paths["cache_dir"], payload["identity"])
                identity_id = identity["identity_id"]
            else:
                identity_id = payload.get("identity_id")
            if not identity_id:
                return api_response(False, "identity_id is required.", error="missing_identity")
            assignment = assign_tracklet(
                paths["cache_dir"],
                int(payload.get("track_id")),
                str(identity_id),
                payload.get("frame_start"),
                payload.get("frame_end"),
                float(payload.get("confidence", 1.0)),
                str(payload.get("source", "manual")),
            )
            return api_response(True, "Tracklet assigned.", assignment)
        except Exception as exc:
            return api_response(False, "Tracklet could not be assigned.", error=str(exc))

    @app.post("/runs/{run_name}/tracklets/unassign")
    def tracklets_unassign(run_name: str, payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            project_ref = payload.get("project")
            if not project_ref:
                return api_response(False, "project is required.", error="missing_project")
            _, _, paths = backend_project_paths(project_ref, run_name)
            removed = unassign_tracklet(paths["cache_dir"], int(payload.get("track_id")), payload.get("frame_start"), payload.get("frame_end"))
            return api_response(True, "Tracklet unassigned.", {"removed_count": removed})
        except Exception as exc:
            return api_response(False, "Tracklet could not be unassigned.", error=str(exc))

    @app.post("/runs/{run_name}/tracklets/merge")
    def tracklets_merge(run_name: str, payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            project_ref = payload.get("project")
            if not project_ref:
                return api_response(False, "project is required.", error="missing_project")
            _, _, paths = backend_project_paths(project_ref, run_name)
            result = merge_tracklets(
                paths["cache_dir"],
                [int(v) for v in payload.get("track_ids") or []],
                payload.get("identity_id"),
                payload.get("player_name"),
                str(payload.get("source", "manual")),
            )
            return api_response(True, "Tracklets merged.", result)
        except Exception as exc:
            return api_response(False, "Tracklets could not be merged.", error=str(exc))

    @app.post("/runs/{run_name}/tracklets/split")
    def tracklets_split(run_name: str, payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            project_ref = payload.get("project")
            if not project_ref:
                return api_response(False, "project is required.", error="missing_project")
            _, _, paths = backend_project_paths(project_ref, run_name)
            result = split_tracklet(
                paths["cache_dir"],
                int(payload.get("track_id")),
                int(payload.get("split_frame")),
                payload.get("left_identity_id"),
                payload.get("right_identity_id"),
                str(payload.get("source", "manual")),
            )
            return api_response(True, "Tracklet split recorded.", result)
        except Exception as exc:
            return api_response(False, "Tracklet could not be split.", error=str(exc))

    @app.get("/runs/{run_name}/selected-players")
    def selected_players_get(run_name: str, project: str = Query(...)) -> dict[str, Any]:
        try:
            _, _, paths = backend_project_paths(project, run_name)
            return api_response(True, "Selected players loaded.", load_selected_players(paths["cache_dir"]))
        except Exception as exc:
            return api_response(False, "Selected players could not be loaded.", error=str(exc))

    @app.post("/runs/{run_name}/selected-players")
    def selected_players_set(run_name: str, project: str | None = Query(None), payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        try:
            project_ref = project or payload.get("project")
            if not project_ref:
                return api_response(False, "project is required.", error="missing_project")
            _, _, paths = backend_project_paths(project_ref, run_name)
            data = {key: payload.get(key) for key in ["identity_ids", "track_ids", "analysis_mode", "notes"] if key in payload}
            save_selected_players(paths["cache_dir"], data)
            return api_response(True, "Selected players saved.", load_selected_players(paths["cache_dir"]))
        except Exception as exc:
            return api_response(False, "Selected players could not be saved.", error=str(exc))

    @app.get("/runs/{run_name}/reid/merge-candidates")
    def reid_merge_candidates(run_name: str, project: str = Query(...)) -> dict[str, Any]:
        try:
            _, _, paths = backend_project_paths(project, run_name)
            report = load_reid_report(paths)
            outputs = report.get("outputs") or {}
            data = {
                "method": report.get("method"),
                "candidate_count": int(report.get("merge_candidate_count") or len(report.get("merge_candidates") or [])),
                "candidates": report.get("merge_candidates") or [],
                "report_path": outputs.get("similarity_report_json") or str(paths["outputs_dir"] / "reid_similarity_report.json"),
                "matrix_path": outputs.get("similarity_matrix_png"),
                "crops_dir": outputs.get("reid_crops_dir"),
                "report": report,
            }
            return api_response(True, "ReID merge candidates loaded.", data)
        except Exception as exc:
            return api_response(False, "ReID merge candidates could not be loaded.", error=str(exc))


    @app.post("/run/build-tracklet-summary")
    def run_build_tracklet_summary(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        command = command_base("build_tracklet_summary.py") + ["--project", str(project_ref)]
        add_optional(command, "--run-name", payload.get("run_name"))
        add_optional(command, "--crop-count", payload.get("crop_count"))
        if payload.get("no_images"):
            command.append("--no-images")
        if payload.get("force"):
            command.append("--force")
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="run/build-tracklet-summary", metadata={"project": project_ref, "run_name": payload.get("run_name"), "max_frames": payload.get("max_frames")})
        return api_response(True, "Build tracklet summary job started.", jobs.job_to_dict(job), job_id=job.job_id)

    @app.post("/run/standardize-tracks")
    def run_standardize_tracks(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        command = command_base("standardize_all_tracks.py") + ["--project", str(project_ref)]
        add_optional(command, "--run-name", payload.get("run_name"))
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="run/standardize-tracks", metadata={"project": project_ref, "run_name": payload.get("run_name"), "max_frames": payload.get("max_frames")})
        return api_response(True, "Standardize tracks job started.", jobs.job_to_dict(job), job_id=job.job_id)

    @app.post("/run/reid-extract")
    def run_reid_extract(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        command = command_base("extract_reid_embeddings.py") + ["--project", str(project_ref)]
        for key, option in [
            ("run_name", "--run-name"),
            ("method", "--method"),
            ("model_name", "--model-name"),
            ("device", "--device"),
            ("max_crops_per_tracklet", "--max-crops-per-tracklet"),
            ("min_tracklet_frames", "--min-tracklet-frames"),
            ("min_confidence", "--min-confidence"),
            ("padding_ratio", "--padding-ratio"),
            ("similarity_threshold", "--similarity-threshold"),
            ("max_candidates", "--max-candidates"),
        ]:
            add_optional(command, option, payload.get(key))
        if payload.get("use_sam_crop"):
            command.append("--use-sam-crop")
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="run/reid-extract", metadata={"project": project_ref, "run_name": payload.get("run_name"), "max_frames": payload.get("max_frames")})
        return api_response(True, "ReID extraction job started.", jobs.job_to_dict(job), job_id=job.job_id)

    @app.post("/run/validate-match-analysis")
    def run_validate_match_analysis(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        command = command_base("validate_match_analysis.py") + ["--project", str(project_ref)]
        add_optional(command, "--run-name", payload.get("run_name"))
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="run/validate-match-analysis", metadata={"project": project_ref, "run_name": payload.get("run_name"), "max_frames": payload.get("max_frames")})
        return api_response(True, "Match validation job started.", jobs.job_to_dict(job), job_id=job.job_id)

    @app.post("/run/validate-identity")
    def run_validate_identity(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        project_ref = payload.get("project")
        if not project_ref:
            return api_response(False, "project is required.", error="missing_project")
        command = command_base("validate_identity.py") + ["--project", str(project_ref)]
        add_optional(command, "--run-name", payload.get("run_name"))
        job = jobs.start_job(command, cwd=PROJECT_ROOT, name="run/validate-identity", metadata={"project": project_ref, "run_name": payload.get("run_name"), "max_frames": payload.get("max_frames")})
        return api_response(True, "Identity validation job started.", jobs.job_to_dict(job), job_id=job.job_id)

    return app


app = None


def main() -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args()
    try:
        import uvicorn
    except ModuleNotFoundError:
        print("FastAPI backend dependencies are missing.")
        print("Install them with: python -m pip install -r requirements-backend.txt")
        return 1
    uvicorn.run("backend_api:create_app", factory=True, host=args.host, port=args.port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())











