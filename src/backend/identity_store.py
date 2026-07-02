from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


IDENTITIES_FILE = "identities.json"
SELECTED_PLAYERS_FILE = "selected_players.json"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_identity_document() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": utc_now_iso(),
        "identities": [],
        "tracklet_assignments": [],
        "merge_history": [],
        "split_history": [],
    }


def default_selected_players() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": utc_now_iso(),
        "analysis_mode": "all",
        "identity_ids": [],
        "track_ids": [],
        "notes": "",
    }


def _read_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return dict(default)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return dict(default)
    if not isinstance(data, dict):
        return dict(default)
    merged = dict(default)
    merged.update(data)
    return merged


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = utc_now_iso()
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def identity_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / IDENTITIES_FILE


def selected_players_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / SELECTED_PLAYERS_FILE


def load_identity_store(cache_dir: str | Path) -> dict[str, Any]:
    return _read_json(identity_path(cache_dir), default_identity_document())


def save_identity_store(cache_dir: str | Path, store: dict[str, Any]) -> None:
    _write_json(identity_path(cache_dir), store)


def load_selected_players(cache_dir: str | Path) -> dict[str, Any]:
    return _read_json(selected_players_path(cache_dir), default_selected_players())


def save_selected_players(cache_dir: str | Path, data: dict[str, Any]) -> None:
    normalized = default_selected_players()
    normalized.update(data or {})
    mode = str(normalized.get("analysis_mode") or "all")
    if mode not in {"single", "multi", "team", "all"}:
        mode = "all"
    normalized["analysis_mode"] = mode
    normalized["identity_ids"] = [str(v) for v in normalized.get("identity_ids") or []]
    normalized["track_ids"] = [int(v) for v in normalized.get("track_ids") or [] if str(v).strip()]
    _write_json(selected_players_path(cache_dir), normalized)


def create_identity(
    cache_dir: str | Path,
    player_name: str | None = None,
    jersey_number: str | int | None = None,
    team_label: str | None = None,
    role_label: str | None = None,
    notes: str | None = None,
    identity_id: str | None = None,
) -> dict[str, Any]:
    store = load_identity_store(cache_dir)
    identity_id = identity_id or f"id_{uuid.uuid4().hex[:10]}"
    identity = {
        "identity_id": str(identity_id),
        "player_name": player_name or "",
        "jersey_number": str(jersey_number) if jersey_number is not None else "",
        "team_label": team_label or "unknown",
        "role_label": role_label or "unknown",
        "notes": notes or "",
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
    }
    identities = [item for item in store.get("identities", []) if item.get("identity_id") != identity_id]
    identities.append(identity)
    store["identities"] = identities
    save_identity_store(cache_dir, store)
    return identity


def upsert_identity(cache_dir: str | Path, identity: dict[str, Any]) -> dict[str, Any]:
    identity_id = str(identity.get("identity_id") or f"id_{uuid.uuid4().hex[:10]}")
    current = get_identity(cache_dir, identity_id) or {}
    current.update(identity)
    current["identity_id"] = identity_id
    current["updated_at"] = utc_now_iso()
    store = load_identity_store(cache_dir)
    store["identities"] = [item for item in store.get("identities", []) if item.get("identity_id") != identity_id]
    store["identities"].append(current)
    save_identity_store(cache_dir, store)
    return current


def get_identity(cache_dir: str | Path, identity_id: str) -> dict[str, Any] | None:
    store = load_identity_store(cache_dir)
    for identity in store.get("identities", []):
        if str(identity.get("identity_id")) == str(identity_id):
            return identity
    return None


def assign_tracklet(
    cache_dir: str | Path,
    track_id: int,
    identity_id: str,
    frame_start: int | None = None,
    frame_end: int | None = None,
    confidence: float = 1.0,
    source: str = "manual",
) -> dict[str, Any]:
    store = load_identity_store(cache_dir)
    assignment = {
        "assignment_id": f"assign_{uuid.uuid4().hex[:10]}",
        "track_id": int(track_id),
        "frame_start": int(frame_start) if frame_start is not None else None,
        "frame_end": int(frame_end) if frame_end is not None else None,
        "identity_id": str(identity_id),
        "confidence": float(confidence),
        "source": source,
        "created_at": utc_now_iso(),
    }
    # Replace overlapping assignment for the same track/frame range from manual edits.
    retained = []
    for item in store.get("tracklet_assignments", []):
        if int(item.get("track_id", -1)) != int(track_id):
            retained.append(item)
            continue
        if item.get("frame_start") == assignment["frame_start"] and item.get("frame_end") == assignment["frame_end"]:
            continue
        retained.append(item)
    retained.append(assignment)
    store["tracklet_assignments"] = retained
    save_identity_store(cache_dir, store)
    return assignment


def unassign_tracklet(
    cache_dir: str | Path,
    track_id: int,
    frame_start: int | None = None,
    frame_end: int | None = None,
) -> int:
    store = load_identity_store(cache_dir)
    before = len(store.get("tracklet_assignments", []))
    retained = []
    for item in store.get("tracklet_assignments", []):
        if int(item.get("track_id", -1)) != int(track_id):
            retained.append(item)
            continue
        if frame_start is not None and item.get("frame_start") != int(frame_start):
            retained.append(item)
            continue
        if frame_end is not None and item.get("frame_end") != int(frame_end):
            retained.append(item)
            continue
    store["tracklet_assignments"] = retained
    save_identity_store(cache_dir, store)
    return before - len(retained)


def merge_tracklets(
    cache_dir: str | Path,
    track_ids: list[int],
    identity_id: str | None = None,
    player_name: str | None = None,
    source: str = "manual",
) -> dict[str, Any]:
    if not identity_id:
        identity = create_identity(cache_dir, player_name=player_name, notes="Created by merge_tracklets")
        identity_id = identity["identity_id"]
    assignments = [assign_tracklet(cache_dir, track_id=int(tid), identity_id=identity_id, source=source) for tid in track_ids]
    store = load_identity_store(cache_dir)
    event = {
        "event_id": f"merge_{uuid.uuid4().hex[:10]}",
        "track_ids": [int(v) for v in track_ids],
        "identity_id": identity_id,
        "source": source,
        "created_at": utc_now_iso(),
    }
    store.setdefault("merge_history", []).append(event)
    save_identity_store(cache_dir, store)
    return {"identity_id": identity_id, "assignments": assignments, "event": event}


def split_tracklet(
    cache_dir: str | Path,
    track_id: int,
    split_frame: int,
    left_identity_id: str | None = None,
    right_identity_id: str | None = None,
    source: str = "manual",
) -> dict[str, Any]:
    removed = unassign_tracklet(cache_dir, track_id)
    assignments = []
    if left_identity_id:
        assignments.append(assign_tracklet(cache_dir, track_id, left_identity_id, frame_end=int(split_frame), source=source))
    if right_identity_id:
        assignments.append(assign_tracklet(cache_dir, track_id, right_identity_id, frame_start=int(split_frame) + 1, source=source))
    store = load_identity_store(cache_dir)
    event = {
        "event_id": f"split_{uuid.uuid4().hex[:10]}",
        "track_id": int(track_id),
        "split_frame": int(split_frame),
        "left_identity_id": left_identity_id,
        "right_identity_id": right_identity_id,
        "removed_assignments": removed,
        "source": source,
        "created_at": utc_now_iso(),
    }
    store.setdefault("split_history", []).append(event)
    save_identity_store(cache_dir, store)
    return {"assignments": assignments, "event": event}


def assignment_for_track_frame(store: dict[str, Any], track_id: int, frame_index: int | None = None) -> dict[str, Any] | None:
    matches = []
    for item in store.get("tracklet_assignments", []):
        try:
            if int(item.get("track_id")) != int(track_id):
                continue
        except Exception:
            continue
        start = item.get("frame_start")
        end = item.get("frame_end")
        if frame_index is not None:
            if start is not None and int(frame_index) < int(start):
                continue
            if end is not None and int(frame_index) > int(end):
                continue
        matches.append(item)
    if not matches:
        return None
    matches.sort(key=lambda item: float(item.get("confidence") or 0.0), reverse=True)
    return matches[0]


def identity_lookup(store: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item.get("identity_id")): item for item in store.get("identities", [])}
