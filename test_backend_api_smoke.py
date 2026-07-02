from __future__ import annotations

import json
import shutil
from pathlib import Path

from src.backend.api_helpers import error_response, success_response

PROJECT_ROOT = Path(__file__).resolve().parent
SMOKE_PROJECT = PROJECT_ROOT / "projects" / "_backend_smoke"
RUN_NAME = "smoke_run"


def assert_response_shape(payload: dict, expected_success: bool) -> None:
    assert set(payload.keys()) == {"success", "message", "data", "error"}, payload
    assert payload["success"] is expected_success, payload
    if expected_success:
        assert payload["error"] is None, payload
    else:
        assert payload["data"] is None, payload
        assert isinstance(payload["error"], dict), payload
        assert {"code", "detail", "hint"}.issubset(payload["error"].keys()), payload


def write_smoke_video(path: Path) -> bool:
    try:
        import cv2
        import numpy as np
    except Exception:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180))
    if not writer.isOpened():
        return False
    frame = np.full((180, 320, 3), 32, dtype=np.uint8)
    cv2.rectangle(frame, (120, 50), (160, 150), (80, 180, 255), -1)
    writer.write(frame)
    writer.release()
    return path.exists()


def prepare_smoke_project() -> None:
    if SMOKE_PROJECT.exists():
        shutil.rmtree(SMOKE_PROJECT)
    (SMOKE_PROJECT / "source").mkdir(parents=True, exist_ok=True)
    cache_dir = SMOKE_PROJECT / "runs" / RUN_NAME / "cache"
    outputs_dir = SMOKE_PROJECT / "runs" / RUN_NAME / "outputs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    video_path = SMOKE_PROJECT / "source" / "smoke.mp4"
    video_available = write_smoke_video(video_path)
    project = {
        "project_name": "_backend_smoke",
        "video_path": "source/smoke.mp4",
        "original_video_path": str(video_path),
        "fps": 30.0,
        "frame_width": 320,
        "frame_height": 180,
        "total_frames": 1,
        "duration_sec": 1 / 30,
        "runs": {RUN_NAME: {}},
    }
    (SMOKE_PROJECT / "project.json").write_text(json.dumps(project, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (cache_dir / "all_tracks.csv").write_text(
        "frame_index,time_sec,track_id,bbox_x1,bbox_y1,bbox_x2,bbox_y2,foot_x,foot_y,confidence,team_label,role_label,target_score\n"
        "0,0.0,12,120,50,160,150,140,150,0.9,team_a,player,0.75\n",
        encoding="utf-8",
        newline="\n",
    )
    (outputs_dir / "summary.json").write_text("{}\n", encoding="utf-8")
    if not video_available:
        print("[WARN] OpenCV video writer unavailable; overlay smoke will be skipped.")


def cleanup_smoke_project() -> None:
    if SMOKE_PROJECT.exists():
        shutil.rmtree(SMOKE_PROJECT)


def run_direct_contract_checks() -> None:
    ok = success_response("ok", {"value": 1})
    ng = error_response("ng", code="sample_error", detail="detail", hint="hint")
    assert_response_shape(ok, True)
    assert_response_shape(ng, False)


def run_http_smoke() -> None:
    try:
        from fastapi.testclient import TestClient
        import backend_api
    except ModuleNotFoundError as exc:
        print(f"[SKIP] FastAPI smoke skipped because optional backend dependency is missing: {exc.name}")
        return
    prepare_smoke_project()
    try:
        client = TestClient(backend_api.create_app())
        response = client.get("/health")
        assert response.status_code == 200
        assert_response_shape(response.json(), True)

        response = client.get("/projects")
        assert response.status_code == 200
        assert_response_shape(response.json(), True)

        response = client.post(
            f"/runs/{RUN_NAME}/identities/create",
            json={"project": str(SMOKE_PROJECT), "player_name": "Smoke Player", "jersey_number": "9", "team_label": "team_a"},
        )
        assert_response_shape(response.json(), True)
        identity_id = response.json()["data"]["identity_id"]

        response = client.post(
            f"/runs/{RUN_NAME}/tracklets/assign",
            json={"project": str(SMOKE_PROJECT), "track_id": 12, "identity_id": identity_id, "frame_start": 0, "frame_end": 0},
        )
        assert_response_shape(response.json(), True)

        response = client.get(f"/runs/{RUN_NAME}/identities", params={"project": str(SMOKE_PROJECT)})
        assert_response_shape(response.json(), True)
        assert response.json()["data"]["identities"], response.json()

        response = client.post(
            f"/runs/{RUN_NAME}/selected-players",
            json={"project": str(SMOKE_PROJECT), "identity_ids": [identity_id], "track_ids": [12], "analysis_mode": "single"},
        )
        assert_response_shape(response.json(), True)

        response = client.get(f"/runs/{RUN_NAME}/selected-players", params={"project": str(SMOKE_PROJECT)})
        assert_response_shape(response.json(), True)
        assert response.json()["data"]["analysis_mode"] == "single"

        response = client.get(f"/runs/{RUN_NAME}/frames/0/detections", params={"project": str(SMOKE_PROJECT)})
        assert_response_shape(response.json(), True)
        assert response.json()["data"]["detections"][0]["identity_id"] == identity_id

        response = client.get(f"/runs/{RUN_NAME}/frames/0/summary", params={"project": str(SMOKE_PROJECT)})
        assert_response_shape(response.json(), True)
        assert response.json()["data"]["detection_count"] == 1

        response = client.get(f"/runs/{RUN_NAME}/frames/0/overlay", params={"project": str(SMOKE_PROJECT), "return_path": "true"})
        assert_response_shape(response.json(), True)
        assert Path(response.json()["data"]["path"]).exists()

        response = client.get("/outputs/list", params={"project": str(SMOKE_PROJECT), "run_name": RUN_NAME})
        assert_response_shape(response.json(), True)

        response = client.get("/runs/bad run/identities", params={"project": str(SMOKE_PROJECT)})
        assert_response_shape(response.json(), False)
    finally:
        cleanup_smoke_project()


def main() -> int:
    run_direct_contract_checks()
    run_http_smoke()
    print("backend api smoke: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
