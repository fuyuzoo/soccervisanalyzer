from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.backend.identity_store import load_identity_store
from src.match_analysis.common import load_json_safe, read_csv_or_empty, write_json, write_text
from src.project.project_io import ensure_project_dirs, load_project
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate identity, tracklet assignment, and ReID merge-candidate consistency.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-name")
    return parser


def add_check(checks: list[dict[str, Any]], key: str, severity: str, message: str, value: Any = None) -> None:
    checks.append({"key": key, "severity": severity, "message": message, "value": value})


def safe_int(value: Any, default: int | None = None) -> int | None:
    try:
        if value is None or str(value).lower() == "nan":
            return default
        return int(float(value))
    except Exception:
        return default


def intervals_overlap(a_start: int | None, a_end: int | None, b_start: int | None, b_end: int | None) -> bool:
    a0 = -10**12 if a_start is None else int(a_start)
    a1 = 10**12 if a_end is None else int(a_end)
    b0 = -10**12 if b_start is None else int(b_start)
    b1 = 10**12 if b_end is None else int(b_end)
    return max(a0, b0) <= min(a1, b1)


def assignment_identity_for_track(assignments: list[dict[str, Any]], track_id: int) -> str:
    matches = [item for item in assignments if safe_int(item.get("track_id")) == int(track_id)]
    if not matches:
        return ""
    matches.sort(key=lambda item: float(item.get("confidence") or 0.0), reverse=True)
    return str(matches[0].get("identity_id") or "")


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Identity Validation Report",
        "",
        f"- overall_status: {report.get('overall_status')}",
        f"- identity_count: {report.get('identity_count')}",
        f"- assigned_tracklet_count: {report.get('assigned_tracklet_count')}",
        f"- unassigned_tracklet_count: {report.get('unassigned_tracklet_count')}",
        f"- reid_candidate_count: {report.get('reid_candidate_count')}",
        "",
        "## Checks",
    ]
    for check in report.get("checks", []):
        lines.append(f"- [{check.get('severity')}] {check.get('key')}: {check.get('message')} ({check.get('value')})")
    lines.extend(["", "## Recommendations"])
    for item in report.get("recommendations", []):
        lines.append(f"- {item}")
    write_text(path, "\n".join(lines) + "\n")


def run(args: argparse.Namespace) -> dict[str, Any]:
    _, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    store = load_identity_store(paths["cache_dir"])
    all_tracks = read_csv_or_empty(paths["all_tracks_csv"])
    standardized = read_csv_or_empty(paths["players_tracks_standardized_csv"])
    tracks = standardized if not standardized.empty else all_tracks
    reid_report = load_json_safe(paths["outputs_dir"] / "reid_similarity_report.json")
    reid_candidates_payload = load_json_safe(paths["outputs_dir"] / "reid_merge_candidates.json")
    reid_candidates = reid_candidates_payload.get("candidates") or reid_report.get("merge_candidates") or []

    checks: list[dict[str, Any]] = []
    recommendations: list[str] = []
    identities = store.get("identities") or []
    assignments = store.get("tracklet_assignments") or []
    identity_ids = {str(item.get("identity_id")) for item in identities}
    identity_by_id = {str(item.get("identity_id")): item for item in identities}
    assigned_track_ids = {int(item.get("track_id")) for item in assignments if safe_int(item.get("track_id")) is not None}
    existing_track_ids: set[int] = set()
    if not tracks.empty and "track_id" in tracks.columns:
        existing_track_ids = {int(v) for v in pd.to_numeric(tracks["track_id"], errors="coerce").dropna().unique().tolist()}

    missing_identity_refs = [item for item in assignments if str(item.get("identity_id")) not in identity_ids]
    add_check(
        checks,
        "assignment_identity_refs",
        "error" if missing_identity_refs else "ok",
        "Assignments reference missing identity_id." if missing_identity_refs else "Assignment identity references are valid.",
        len(missing_identity_refs),
    )

    missing_track_refs = [item for item in assignments if existing_track_ids and safe_int(item.get("track_id"), -999999) not in existing_track_ids]
    add_check(
        checks,
        "assignment_track_refs",
        "warning" if missing_track_refs else "ok",
        "Assignments reference track_id not found in tracks." if missing_track_refs else "Assignment track references are valid.",
        len(missing_track_refs),
    )

    overlaps = []
    for idx, a in enumerate(assignments):
        for b in assignments[idx + 1 :]:
            if str(a.get("identity_id")) != str(b.get("identity_id")):
                continue
            if safe_int(a.get("track_id"), -1) == safe_int(b.get("track_id"), -2):
                continue
            if intervals_overlap(a.get("frame_start"), a.get("frame_end"), b.get("frame_start"), b.get("frame_end")):
                overlaps.append({"identity_id": a.get("identity_id"), "a": a, "b": b})
    add_check(
        checks,
        "identity_time_overlap",
        "warning" if overlaps else "ok",
        "Same identity has overlapping tracklets." if overlaps else "No time-overlap in same identity assignments.",
        len(overlaps),
    )

    team_mismatches = []
    if not tracks.empty and "team_label" in tracks.columns:
        track_team_modes: dict[int, str] = {}
        for track_id, group in tracks.groupby("track_id"):
            mode = group["team_label"].dropna().astype(str).mode()
            track_team_modes[int(track_id)] = str(mode.iloc[0]) if not mode.empty else "unknown"
        for item in assignments:
            identity = identity_by_id.get(str(item.get("identity_id"))) or {}
            identity_team = str(identity.get("team_label") or "unknown")
            if identity_team == "unknown":
                continue
            track_team = track_team_modes.get(safe_int(item.get("track_id"), -1), "unknown")
            if track_team not in {identity_team, "unknown"}:
                team_mismatches.append(
                    {
                        "track_id": item.get("track_id"),
                        "identity_id": item.get("identity_id"),
                        "identity_team": identity_team,
                        "track_team": track_team,
                    }
                )
    add_check(
        checks,
        "team_label_mismatch",
        "warning" if team_mismatches else "ok",
        "identity and tracklet team_label mismatch candidates found." if team_mismatches else "No clear team_label mismatches.",
        len(team_mismatches),
    )

    jersey_seen: dict[tuple[str, str], list[str]] = {}
    for identity in identities:
        jersey = str(identity.get("jersey_number") or "").strip()
        if not jersey:
            continue
        key = (str(identity.get("team_label") or "unknown"), jersey)
        jersey_seen.setdefault(key, []).append(str(identity.get("identity_id")))
    jersey_duplicates = {f"{team}:{jersey}": ids for (team, jersey), ids in jersey_seen.items() if len(ids) >= 2}
    add_check(
        checks,
        "jersey_number_duplicates",
        "warning" if jersey_duplicates else "ok",
        "Duplicate jersey numbers exist in the same team." if jersey_duplicates else "No duplicate jersey numbers in the same team.",
        jersey_duplicates,
    )

    high_reid_conflicts = []
    low_same_identity = []
    likely_team_mismatch = []
    likely_temporal_overlap = []
    for cand in reid_candidates:
        track_a = safe_int(cand.get("track_id_a"))
        track_b = safe_int(cand.get("track_id_b"))
        if track_a is None or track_b is None:
            continue
        similarity = float(cand.get("similarity") or 0.0)
        rec = str(cand.get("recommendation") or "")
        ida = assignment_identity_for_track(assignments, track_a)
        idb = assignment_identity_for_track(assignments, track_b)
        if rec == "likely_same" and ida and idb and ida != idb:
            high_reid_conflicts.append(cand)
        if ida and idb and ida == idb and similarity < 0.55:
            low_same_identity.append(cand)
        if rec == "likely_same" and cand.get("team_label_match") is False:
            likely_team_mismatch.append(cand)
        if rec == "likely_same" and cand.get("temporal_overlap") is True:
            likely_temporal_overlap.append(cand)

    add_check(
        checks,
        "reid_similarity_conflict",
        "warning" if high_reid_conflicts else "ok",
        "ReID likely_same candidates are assigned to different identities." if high_reid_conflicts else "No ReID likely_same conflict with assigned identities.",
        len(high_reid_conflicts),
    )
    add_check(
        checks,
        "reid_low_similarity_same_identity",
        "warning" if low_same_identity else "ok",
        "Tracklets assigned to the same identity have low ReID similarity." if low_same_identity else "No low-similarity same-identity ReID warning.",
        len(low_same_identity),
    )
    add_check(
        checks,
        "reid_likely_team_mismatch",
        "warning" if likely_team_mismatch else "ok",
        "ReID likely_same includes team_label mismatch." if likely_team_mismatch else "No likely_same team mismatch.",
        len(likely_team_mismatch),
    )
    add_check(
        checks,
        "reid_likely_temporal_overlap",
        "warning" if likely_temporal_overlap else "ok",
        "ReID likely_same includes temporal overlap." if likely_temporal_overlap else "No likely_same temporal overlap.",
        len(likely_temporal_overlap),
    )

    unassigned = sorted(existing_track_ids - assigned_track_ids)
    if unassigned:
        recommendations.append("Some tracklets are unassigned. Use contact sheet + ReID candidates to assign identities manually.")
    if overlaps:
        recommendations.append("Review same-identity time overlap. Split/merge assignments may need correction.")
    if high_reid_conflicts:
        recommendations.append("Review ReID likely_same pairs that are assigned to different identities before merging.")
    if likely_team_mismatch or likely_temporal_overlap:
        recommendations.append("Do not auto-merge ReID candidates with team mismatch or temporal overlap; require human confirmation.")
    if not reid_candidates:
        recommendations.append("No ReID candidates found. Run extract_reid_embeddings.py --method fallback or lower similarity threshold.")

    severities = {check["severity"] for check in checks}
    overall = "error" if "error" in severities else "warning" if "warning" in severities else "ok"
    report = {
        "overall_status": overall,
        "identity_count": len(identities),
        "assigned_tracklet_count": len(assigned_track_ids),
        "unassigned_tracklet_count": len(unassigned),
        "unassigned_track_ids": unassigned[:200],
        "reid_candidate_count": len(reid_candidates),
        "checks": checks,
        "recommendations": recommendations,
        "details": {
            "missing_identity_refs": missing_identity_refs,
            "missing_track_refs": missing_track_refs,
            "overlaps": overlaps[:50],
            "team_mismatches": team_mismatches[:50],
            "reid_conflicts": high_reid_conflicts[:50],
            "reid_low_same_identity": low_same_identity[:50],
            "reid_team_mismatch": likely_team_mismatch[:50],
            "reid_temporal_overlap": likely_temporal_overlap[:50],
        },
    }
    outputs = paths["outputs_dir"]
    write_json(outputs / "identity_validation_report.json", report)
    write_markdown(outputs / "identity_validation_report.md", report)
    return report


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        report = run(args)
        print_info(f"identity validation: {report['overall_status']} unassigned={report['unassigned_tracklet_count']} reid_candidates={report['reid_candidate_count']}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"identity validation failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
