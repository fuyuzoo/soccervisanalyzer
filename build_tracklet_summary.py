from __future__ import annotations

import argparse

from src.backend.tracklet_service import build_tracklet_summary
from src.utils import AppError, configure_utf8_stdio, print_error, print_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build tracklet summary and optional crop/contact-sheet images for identity tagging.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project", required=True, help="projects/<name> or project.json")
    parser.add_argument("--run-name", help="run name")
    parser.add_argument("--crop-count", type=int, default=5, help="representative crops per tracklet")
    parser.add_argument("--no-images", action="store_true", help="only write cache/tracklet_summary.json")
    parser.add_argument("--force", action="store_true", help="regenerate existing crop/contact-sheet files")
    return parser


def main() -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args()
    try:
        summary = build_tracklet_summary(
            project_ref=args.project,
            run_name=args.run_name,
            crop_count=max(1, int(args.crop_count)),
            generate_images=not args.no_images,
            force=bool(args.force),
        )
        print_info(
            "tracklet summary built: "
            f"tracklets={summary.get('tracklet_count')} "
            f"summary={summary.get('outputs', {}).get('summary_json')}"
        )
        if not args.no_images:
            print_info(f"contact sheet: {summary.get('outputs', {}).get('contact_sheet_png')}")
            print_info(f"crops dir: {summary.get('outputs', {}).get('crops_dir')}")
        return 0
    except AppError as exc:
        print_error(str(exc))
        return 1
    except Exception as exc:
        print_error(f"tracklet summary build failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
