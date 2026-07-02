from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.utils import configure_utf8_stdio


TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


class SmokeError(RuntimeError):
    def __init__(self, step: str, message: str, payload: Any = None) -> None:
        super().__init__(f"[{step}] {message}")
        self.step = step
        self.payload = payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smoke-test backend_api.py endpoints for C# frontend integration. backend_api.py must already be running.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8765", help="backend_api.py base URL")
    parser.add_argument("--project", required=True, help="projects/<name> or project.json")
    parser.add_argument("--run-name", required=True, help="Run name to test")
    parser.add_argument("--frame-index", type=int, help="Frame index to test. If omitted, infer from all_tracks.csv.")
    parser.add_argument("--run-tracking", action="store_true", help="Also start the heavy tracking job")
    parser.add_argument("--target-profile", help="target_profile.json passed to /run/tracking")
    parser.add_argument("--preset", help="Preset passed to /run/tracking")
    parser.add_argument("--device", default="cuda", help="Device passed to /run/tracking")
    parser.add_argument("--start-frame", type=int, help="start-frame passed to /run/tracking")
    parser.add_argument("--max-frames", type=int, default=300, help="max-frames passed to /run/tracking")
    parser.add_argument("--allow-interactive-roi", action="store_true", help="Allow OpenCV ROI selection. Not recommended for C# frontend UX.")
    parser.add_argument("--poll-interval-sec", type=float, default=1.0, help="Job polling interval")
    parser.add_argument("--poll-timeout-sec", type=float, default=3600.0, help="job polling timeout")
    parser.add_argument("--identity-name", default="API Smoke Player", help="Test identity name to create")
    parser.add_argument("--jersey-number", default="99", help="Test jersey number to create")
    parser.add_argument("--team-label", default="team_a", help="team_label to create/select")
    return parser


def print_step(message: str) -> None:
    print(f"[SMOKE] {message}")


def normalize_base_url(value: str) -> str:
    return value.rstrip("/")


def request_json(base_url: str, method: str, path: str, payload: dict[str, Any] | None = None, query: dict[str, Any] | None = None, step: str = "api") -> dict[str, Any]:
    url = normalize_base_url(base_url) + path
    if query:
        clean_query = {k: v for k, v in query.items() if v is not None}
        if clean_query:
            url += "?" + urlencode(clean_query)
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = Request(url, data=body, headers=headers, method=method.upper())
    try:
        with urlopen(req, timeout=30) as response:
            text = response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SmokeError(step, f"HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise SmokeError(step, f"Connection failed: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SmokeError(step, f"Response is not valid JSON: {text[:500]}") from exc
    if set(data.keys()) != {"success", "message", "data", "error"}:
        raise SmokeError(step, "API response keys do not match the unified contract.", data)
    if not data.get("success"):
        raise SmokeError(step, data.get("message") or "API failed", data.get("error"))
    return data


def infer_frame_index(project: str, run_name: str) -> int:
    project_path = Path(project)
    if project_path.name == "project.json":
        project_path = project_path.parent
    candidates = [
        project_path / "runs" / run_name / "cache" / "all_tracks.csv",
        project_path / "runs" / run_name / "outputs" / "players_tracks_standardized.csv",
        project_path / "cache" / "all_tracks.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    value = row.get("frame_index")
                    if value not in (None, ""):
                        return int(float(value))
        except Exception:
            continue
    return 0


def poll_job(base_url: str, job_id: str, interval_sec: float, timeout_sec: float) -> dict[str, Any]:
    started = time.monotonic()
    last_status = ""
    while True:
        response = request_json(base_url, "GET", f"/jobs/{job_id}", step="jobs/status")
        job = response["data"]
        status = str(job.get("status"))
        progress = job.get("progress")
        current = job.get("current_frame")
        total = job.get("total_frames")
        line = f"job={job_id} status={status}"
        if progress is not None:
            line += f" progress={float(progress):.1%}"
        if current is not None or total is not None:
            line += f" frame={current}/{total}"
        if line != last_status:
            print_step(line)
            last_status = line
        if status in TERMINAL_STATUSES:
            if status != "completed":
                raise SmokeError("jobs/status", f"job ended with status={status}", job)
            return job
        if time.monotonic() - started > timeout_sec:
            raise SmokeError("jobs/status", f"timeout after {timeout_sec} sec", job)
        time.sleep(max(0.2, interval_sec))


def maybe_run_tracking(args: argparse.Namespace) -> None:
    if not args.run_tracking:
        print_step("tracking jobはskipします。既存runのAPI確認のみ実行します。")
        return
    if not args.target_profile and not args.allow_interactive_roi:
        raise SmokeError("run/tracking", "--run-tracking requires --target-profile or --allow-interactive-roi.")
    payload: dict[str, Any] = {
        "project": args.project,
        "run_name": args.run_name,
        "device": args.device,
        "max_frames": args.max_frames,
        "allow_interactive_roi": bool(args.allow_interactive_roi),
    }
    for key in ["target_profile", "preset", "start_frame"]:
        value = getattr(args, key)
        if value is not None:
            payload[key] = value
    print_step("POST /run/tracking")
    response = request_json(args.base_url, "POST", "/run/tracking", payload=payload, step="run/tracking")
    job_id = response["data"].get("job_id")
    if not job_id:
        raise SmokeError("run/tracking", "job_id was not returned.", response)
    poll_job(args.base_url, job_id, args.poll_interval_sec, args.poll_timeout_sec)


def main() -> int:
    args = build_parser().parse_args()
    args.base_url = normalize_base_url(args.base_url)
    frame_index = args.frame_index if args.frame_index is not None else infer_frame_index(args.project, args.run_name)
    print_step(f"base_url={args.base_url}")
    print_step(f"project={args.project} run={args.run_name} frame={frame_index}")

    try:
        print_step("GET /health")
        health = request_json(args.base_url, "GET", "/health", step="health")
        print_step(f"health ok: {health['data'].get('python')}")

        print_step("GET /projects")
        projects = request_json(args.base_url, "GET", "/projects", step="projects")
        print_step(f"projects count={len(projects['data'].get('projects', []))}")

        print_step("POST /project/open")
        opened = request_json(args.base_url, "POST", "/project/open", payload={"project": args.project}, step="project/open")
        print_step(f"project opened: {opened['data'].get('project_dir')}")

        maybe_run_tracking(args)

        print_step("GET frame detections")
        detections_response = request_json(
            args.base_url,
            "GET",
            f"/runs/{args.run_name}/frames/{frame_index}/detections",
            query={"project": args.project},
            step="frames/detections",
        )
        detections = detections_response["data"].get("detections") or []
        print_step(f"detections count={len(detections)}")
        if not detections:
            raise SmokeError("frames/detections", "detections is empty. Check frame_index or run_name.", detections_response)
        track_id = detections[0].get("track_id")
        if track_id is None:
            raise SmokeError("frames/detections", "The first detection has no track_id.", detections[0])

        print_step("GET frame overlay path")
        overlay = request_json(
            args.base_url,
            "GET",
            f"/runs/{args.run_name}/frames/{frame_index}/overlay",
            query={"project": args.project, "return_path": "true"},
            step="frames/overlay",
        )
        print_step(f"overlay={overlay['data'].get('path')}")

        print_step("GET identities before create")
        before = request_json(args.base_url, "GET", f"/runs/{args.run_name}/identities", query={"project": args.project}, step="identities/list")
        print_step(f"identities before={len(before['data'].get('identities', []))}")

        print_step("POST identities/create")
        created = request_json(
            args.base_url,
            "POST",
            f"/runs/{args.run_name}/identities/create",
            payload={
                "project": args.project,
                "player_name": args.identity_name,
                "jersey_number": args.jersey_number,
                "team_label": args.team_label,
                "role_label": "player",
                "notes": "created by backend_client_smoke.py",
            },
            step="identities/create",
        )
        identity_id = created["data"].get("identity_id")
        if not identity_id:
            raise SmokeError("identities/create", "identity_id was not returned.", created)
        print_step(f"identity_id={identity_id}")

        print_step("POST tracklets/assign")
        request_json(
            args.base_url,
            "POST",
            f"/runs/{args.run_name}/tracklets/assign",
            payload={
                "project": args.project,
                "track_id": track_id,
                "identity_id": identity_id,
                "frame_start": frame_index,
                "frame_end": frame_index,
                "confidence": 1.0,
                "source": "manual",
            },
            step="tracklets/assign",
        )
        print_step(f"assigned track_id={track_id} -> {identity_id}")

        print_step("POST selected-players")
        selected = request_json(
            args.base_url,
            "POST",
            f"/runs/{args.run_name}/selected-players",
            payload={
                "project": args.project,
                "identity_ids": [identity_id],
                "track_ids": [track_id],
                "analysis_mode": "single",
                "notes": "created by backend_client_smoke.py",
            },
            step="selected-players/save",
        )
        print_step(f"selected mode={selected['data'].get('analysis_mode')}")

        print_step("GET selected-players")
        loaded = request_json(
            args.base_url,
            "GET",
            f"/runs/{args.run_name}/selected-players",
            query={"project": args.project},
            step="selected-players/load",
        )
        print_step(f"selected identities={loaded['data'].get('identity_ids')}")

        print_step("SMOKE OK")
        return 0
    except SmokeError as exc:
        print(f"[SMOKE][ERROR] {exc}", file=sys.stderr)
        if exc.payload is not None:
            print(json.dumps(exc.payload, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


