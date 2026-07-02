from __future__ import annotations

import argparse
import time
from typing import Any

from src.backend.api_helpers import frame_result
from src.backend.identity_store import assign_tracklet, create_identity, load_identity_store, load_selected_players, save_selected_players
from src.backend.tracklet_service import build_tracklet_summary, get_tracklet, load_or_build_tracklet_summary
from src.project.project_io import ensure_project_dirs, load_project
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


class WorkflowError(RuntimeError):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the manual identity tagging workflow without starting the HTTP backend.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> or project.json")
    parser.add_argument("--run-name", required=True, help="run name")
    parser.add_argument("--track-id", type=int, help="track_id to tag. If omitted, use the first tracklet.")
    parser.add_argument("--player-name", default="Smoke Tagged Player", help="test player name")
    parser.add_argument("--jersey-number", default="77", help="test jersey number")
    parser.add_argument("--team-label", default="team_a", help="identity team_label")
    parser.add_argument("--no-rebuild", action="store_true", help="reuse existing tracklet_summary.json when possible")
    return parser


def require(condition: bool, message: str, payload: Any = None) -> None:
    if not condition:
        if payload is not None:
            raise WorkflowError(f"{message}: {payload}")
        raise WorkflowError(message)


def choose_tracklet(summary: dict[str, Any], track_id: int | None) -> dict[str, Any]:
    tracklets = summary.get("tracklets") or []
    require(bool(tracklets), "tracklet summary is empty")
    if track_id is None:
        return tracklets[0]
    item = get_tracklet(summary, int(track_id))
    require(item is not None, f"track_id not found: {track_id}")
    return item


def find_detection(detections: list[dict[str, Any]], track_id: int) -> dict[str, Any] | None:
    for detection in detections:
        try:
            if int(detection.get("track_id")) == int(track_id):
                return detection
        except Exception:
            continue
    return None


def run(args: argparse.Namespace) -> dict[str, Any]:
    project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    if args.no_rebuild:
        summary = load_or_build_tracklet_summary(args.project, args.run_name, generate_images=False)
    else:
        summary = build_tracklet_summary(args.project, args.run_name, generate_images=False, force=True)
    print_info(f"tracklet summary: {summary.get('tracklet_count')} tracklets")

    tracklet = choose_tracklet(summary, args.track_id)
    track_id = int(tracklet["track_id"])
    frame_start = int(tracklet["frame_start"])
    frame_end = int(tracklet["frame_end"])
    preview = tracklet.get("bbox_preview") or {}
    frame_index = int(preview.get("frame_index") or frame_start)
    print_info(f"selected track_id={track_id} frames={frame_start}-{frame_end} preview_frame={frame_index}")

    identity_id = f"smoke_{track_id}_{int(time.time())}"
    identity = create_identity(
        paths["cache_dir"],
        player_name=args.player_name,
        jersey_number=args.jersey_number,
        team_label=args.team_label,
        role_label=str(tracklet.get("role_label") or "player"),
        notes="created by test_identity_tagging_workflow.py",
        identity_id=identity_id,
    )
    print_info(f"created identity={identity['identity_id']} player={identity.get('player_name')} #{identity.get('jersey_number')}")

    assignment = assign_tracklet(
        paths["cache_dir"],
        track_id=track_id,
        identity_id=identity_id,
        frame_start=frame_start,
        frame_end=frame_end,
        confidence=1.0,
        source="manual",
    )
    print_info(f"assigned track_id={track_id} -> identity={identity_id}")

    store = load_identity_store(paths["cache_dir"])
    identities = {item.get("identity_id"): item for item in store.get("identities") or []}
    require(identity_id in identities, "identity was not persisted", store)
    require(any(str(item.get("identity_id")) == identity_id and int(item.get("track_id")) == track_id for item in store.get("tracklet_assignments") or []), "assignment was not persisted", store)

    refreshed = load_or_build_tracklet_summary(args.project, args.run_name, generate_images=False)
    refreshed_tracklet = get_tracklet(refreshed, track_id)
    require(refreshed_tracklet is not None, "assigned tracklet disappeared")
    require(refreshed_tracklet.get("assigned_identity_id") == identity_id, "tracklet assigned_identity_id was not refreshed", refreshed_tracklet)
    require(refreshed_tracklet.get("player_name") == args.player_name, "tracklet player_name was not refreshed", refreshed_tracklet)
    require(str(refreshed_tracklet.get("jersey_number")) == str(args.jersey_number), "tracklet jersey_number was not refreshed", refreshed_tracklet)
    require(refreshed_tracklet.get("assignment_source") == "manual", "tracklet assignment_source missing", refreshed_tracklet)
    require(float(refreshed_tracklet.get("assignment_confidence") or 0) >= 1.0, "tracklet assignment_confidence missing", refreshed_tracklet)
    print_info("tracklet summary identity reflection: ok")

    frame = frame_result(args.project, args.run_name, frame_index)
    detection = find_detection(frame.get("detections") or [], track_id)
    require(detection is not None, "frame detections did not include selected track_id", frame)
    require(detection.get("identity_id") == identity_id, "frame detection identity_id missing", detection)
    require(detection.get("player_name") == args.player_name, "frame detection player_name missing", detection)
    require(str(detection.get("jersey_number")) == str(args.jersey_number), "frame detection jersey_number missing", detection)
    require(detection.get("assignment_source") == "manual", "frame detection assignment_source missing", detection)
    require(float(detection.get("assignment_confidence") or 0) >= 1.0, "frame detection assignment_confidence missing", detection)
    print_info("frame detections identity reflection: ok")

    save_selected_players(
        paths["cache_dir"],
        {
            "analysis_mode": "single",
            "identity_ids": [identity_id],
            "track_ids": [track_id],
            "notes": "created by test_identity_tagging_workflow.py",
        },
    )
    selected = load_selected_players(paths["cache_dir"])
    require(selected.get("analysis_mode") == "single", "selected_players analysis_mode mismatch", selected)
    require(identity_id in selected.get("identity_ids", []), "selected_players identity_ids mismatch", selected)
    require(track_id in selected.get("track_ids", []), "selected_players track_ids mismatch", selected)
    print_info("selected_players save/load: ok")

    return {
        "project": args.project,
        "run_name": args.run_name,
        "track_id": track_id,
        "frame_index": frame_index,
        "identity_id": identity_id,
        "assignment_id": assignment.get("assignment_id"),
        "selected_players": selected,
    }


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        result = run(args)
        print_info("manual identity tagging workflow: ok")
        print_info(f"identity_id={result['identity_id']} track_id={result['track_id']} frame={result['frame_index']}")
        return 0
    except (AppError, WorkflowError) as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"manual identity tagging workflow failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
