from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from extract_reid_embeddings import run as run_reid_extract
from src.project.project_io import ensure_project_dirs, load_project
from src.utils import configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Smoke test ReID merge-candidate generation and API-shaped response.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--method", choices=["auto", "fallback", "torchreid"], default="fallback")
    parser.add_argument("--max-crops-per-tracklet", type=int, default=2)
    parser.add_argument("--min-tracklet-frames", type=int, default=10)
    parser.add_argument("--similarity-threshold", type=float, default=0.75)
    parser.add_argument("--skip-api", action="store_true", help="Only validate output files, not FastAPI TestClient.")
    return parser


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_candidate_payload(payload: dict[str, Any]) -> None:
    assert_true("method" in payload, "payload.method is missing")
    assert_true("candidate_count" in payload, "payload.candidate_count is missing")
    assert_true("candidates" in payload and isinstance(payload["candidates"], list), "payload.candidates must be a list")
    for cand in payload["candidates"][:10]:
        for key in ["track_id_a", "track_id_b", "similarity", "recommendation", "reasons"]:
            assert_true(key in cand, f"candidate.{key} is missing")
        assert_true(cand.get("recommendation") in {"likely_same", "possible", "unlikely"}, "invalid recommendation")


def run(args: argparse.Namespace) -> int:
    project, project_dir = load_project(args.project)
    paths = ensure_project_dirs(project_dir, args.run_name)
    report = run_reid_extract(
        SimpleNamespace(
            project=args.project,
            run_name=args.run_name,
            method=args.method,
            model_name="osnet_x1_0",
            device="auto",
            max_crops_per_tracklet=args.max_crops_per_tracklet,
            min_tracklet_frames=args.min_tracklet_frames,
            min_confidence=0.05,
            padding_ratio=0.08,
            similarity_threshold=args.similarity_threshold,
            max_candidates=200,
            use_sam_crop=False,
        )
    )
    print_info(f"ReID smoke extract method={report.get('method')} tracklets={report.get('tracklet_count')} candidates={report.get('merge_candidate_count')}")

    candidates_path = paths["outputs_dir"] / "reid_merge_candidates.json"
    report_path = paths["outputs_dir"] / "reid_similarity_report.json"
    matrix_path = paths["outputs_dir"] / "reid_similarity_matrix.png"
    assert_true(candidates_path.exists(), f"missing {candidates_path}")
    assert_true(report_path.exists(), f"missing {report_path}")
    assert_true(matrix_path.exists(), f"missing {matrix_path}")
    payload = load_json(candidates_path)
    validate_candidate_payload(payload)

    if not args.skip_api:
        try:
            from fastapi.testclient import TestClient
            from backend_api import create_app

            client = TestClient(create_app())
            response = client.get(f"/runs/{args.run_name}/reid/merge-candidates", params={"project": args.project})
            assert_true(response.status_code == 200, f"API status={response.status_code}: {response.text}")
            body = response.json()
            assert_true(body.get("success") is True, f"API success false: {body}")
            data = body.get("data") or {}
            validate_candidate_payload(data)
            print_info("API merge-candidates response shape ok")
        except ModuleNotFoundError:
            print_info("FastAPI TestClient is not installed; output JSON validation only.")

    print_info("ReID merge candidate smoke test ok")
    return 0


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        return run(args)
    except Exception as exc:
        print_error(f"ReID merge candidate smoke test failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
