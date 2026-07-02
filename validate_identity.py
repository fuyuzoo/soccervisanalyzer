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
    parser = argparse.ArgumentParser(description="identity/tracklet割当の整合性を検証します。")
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-name")
    return parser


def add_check(checks: list[dict[str, Any]], key: str, severity: str, message: str, value: Any = None) -> None:
    checks.append({"key": key, "severity": severity, "message": message, "value": value})


def intervals_overlap(a_start: int | None, a_end: int | None, b_start: int | None, b_end: int | None) -> bool:
    a0 = -10**12 if a_start is None else int(a_start)
    a1 = 10**12 if a_end is None else int(a_end)
    b0 = -10**12 if b_start is None else int(b_start)
    b1 = 10**12 if b_end is None else int(b_end)
    return max(a0, b0) <= min(a1, b1)


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Identity Validation Report",
        "",
        f"- overall_status: {report.get('overall_status')}",
        f"- identity_count: {report.get('identity_count')}",
        f"- assigned_tracklet_count: {report.get('assigned_tracklet_count')}",
        f"- unassigned_tracklet_count: {report.get('unassigned_tracklet_count')}",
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

    checks: list[dict[str, Any]] = []
    recommendations: list[str] = []
    identities = store.get("identities") or []
    assignments = store.get("tracklet_assignments") or []
    identity_ids = {str(item.get("identity_id")) for item in identities}
    assigned_track_ids = {int(item.get("track_id")) for item in assignments if str(item.get("track_id", "")).lstrip("-").isdigit()}
    existing_track_ids: set[int] = set()
    if not tracks.empty and "track_id" in tracks.columns:
        existing_track_ids = {int(v) for v in pd.to_numeric(tracks["track_id"], errors="coerce").dropna().unique().tolist()}

    missing_identity_refs = [item for item in assignments if str(item.get("identity_id")) not in identity_ids]
    add_check(
        checks,
        "assignment_identity_refs",
        "error" if missing_identity_refs else "ok",
        "存在しないidentity_idを参照する割当があります。" if missing_identity_refs else "tracklet割当のidentity参照は有効です。",
        len(missing_identity_refs),
    )

    missing_track_refs = [item for item in assignments if existing_track_ids and int(item.get("track_id", -999999)) not in existing_track_ids]
    add_check(
        checks,
        "assignment_track_refs",
        "warning" if missing_track_refs else "ok",
        "all_tracksに存在しないtrack_id割当があります。" if missing_track_refs else "tracklet割当のtrack_id参照は有効です。",
        len(missing_track_refs),
    )

    overlaps = []
    for idx, a in enumerate(assignments):
        for b in assignments[idx + 1 :]:
            if str(a.get("identity_id")) != str(b.get("identity_id")):
                continue
            if int(a.get("track_id", -1)) == int(b.get("track_id", -2)):
                continue
            if intervals_overlap(a.get("frame_start"), a.get("frame_end"), b.get("frame_start"), b.get("frame_end")):
                overlaps.append({"identity_id": a.get("identity_id"), "a": a, "b": b})
    add_check(
        checks,
        "identity_time_overlap",
        "warning" if overlaps else "ok",
        "同一identityに時間重複する別trackletがあります。" if overlaps else "同一identityの時間重複は見つかりません。",
        len(overlaps),
    )

    team_mismatches = []
    identity_by_id = {str(item.get("identity_id")): item for item in identities}
    if not tracks.empty and "team_label" in tracks.columns:
        for item in assignments:
            identity = identity_by_id.get(str(item.get("identity_id"))) or {}
            identity_team = str(identity.get("team_label") or "unknown")
            if identity_team == "unknown":
                continue
            track_team = tracks[tracks["track_id"].astype(str) == str(item.get("track_id"))]["team_label"].dropna().astype(str).mode()
            if not track_team.empty and track_team.iloc[0] not in {identity_team, "unknown"}:
                team_mismatches.append({"track_id": item.get("track_id"), "identity_id": item.get("identity_id"), "identity_team": identity_team, "track_team": track_team.iloc[0]})
    add_check(
        checks,
        "team_label_mismatch",
        "warning" if team_mismatches else "ok",
        "identityとtrackletのteam_labelが不一致の候補があります。" if team_mismatches else "team_labelの明確な不一致はありません。",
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
        "同一team内で背番号が重複しています。" if jersey_duplicates else "背番号の重複はありません。",
        jersey_duplicates,
    )

    high_reid_conflicts = []
    for cand in reid_report.get("merge_candidates") or []:
        if cand.get("recommendation") != "likely_same":
            continue
        a = int(cand.get("track_id_a"))
        b = int(cand.get("track_id_b"))
        ida = next((str(item.get("identity_id")) for item in assignments if int(item.get("track_id", -1)) == a), "")
        idb = next((str(item.get("identity_id")) for item in assignments if int(item.get("track_id", -1)) == b), "")
        if ida and idb and ida != idb:
            high_reid_conflicts.append(cand)
    add_check(
        checks,
        "reid_similarity_conflict",
        "warning" if high_reid_conflicts else "ok",
        "ReID上は同一候補なのに別identityへ割当済みのtrackletがあります。" if high_reid_conflicts else "ReID類似度との明確な衝突はありません。",
        len(high_reid_conflicts),
    )

    unassigned = sorted(existing_track_ids - assigned_track_ids)
    if unassigned:
        recommendations.append("未割当trackletがあります。C#フロントでidentityを作成し、tracklet_assignmentsへ割り当ててください。")
    if overlaps:
        recommendations.append("同一identityの時間重複は、merge/splitの見直し候補です。")
    if high_reid_conflicts:
        recommendations.append("ReID similarity conflictを確認し、同一人物ならmergeしてください。")

    severities = {check["severity"] for check in checks}
    overall = "error" if "error" in severities else "warning" if "warning" in severities else "ok"
    report = {
        "overall_status": overall,
        "identity_count": len(identities),
        "assigned_tracklet_count": len(assigned_track_ids),
        "unassigned_tracklet_count": len(unassigned),
        "unassigned_track_ids": unassigned[:200],
        "checks": checks,
        "recommendations": recommendations,
        "details": {
            "missing_identity_refs": missing_identity_refs,
            "missing_track_refs": missing_track_refs,
            "overlaps": overlaps[:50],
            "team_mismatches": team_mismatches[:50],
            "reid_conflicts": high_reid_conflicts[:50],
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
        print_info(f"identity validation: {report['overall_status']} unassigned={report['unassigned_tracklet_count']}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"identity検証に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
