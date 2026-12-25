"""CLI: detect and segment the GTA V player character in extracted frames.

Usage:
    python scripts/segment_character.py --frames-dir data/frames/<video_id>
    python scripts/segment_character.py --frames-dir data/frames/<video_id> --user-box box.json
    python scripts/segment_character.py --frames-dir ... --interval 5 --no-overlay
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.detection.character_detector import load_user_box  # noqa: E402
from app.segmentation.segmentation_pipeline import (  # noqa: E402
    SegmentationPipelineError,
    run_segmentation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect and segment the player character across extracted frames."
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        required=True,
        help="Directory with frame_XXXXXX.png and manifest.json (Phase 2 output).",
    )
    parser.add_argument(
        "--user-box",
        type=Path,
        default=None,
        help='JSON file with {"x", "y", "width", "height"}; skips auto detection.',
    )
    parser.add_argument(
        "--detect-every-n",
        type=int,
        default=30,
        help="Re-run detection every N frames in auto mode (default: 30).",
    )
    parser.add_argument(
        "--dilate",
        type=int,
        default=2,
        help="Mask dilation in pixels (default: 2).",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Skip writing inspection overlays.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    frames_dir = args.frames_dir.expanduser().resolve()
    if not frames_dir.is_dir():
        print(f"Error: frames directory not found: {frames_dir}", file=sys.stderr)
        return 1

    user_box = None
    if args.user_box is not None:
        try:
            user_box = load_user_box(args.user_box.expanduser().resolve())
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    masks_dir = frames_dir.parent.parent / "masks" / frames_dir.name

    try:
        result = run_segmentation(
            frames_dir=frames_dir,
            masks_dir=masks_dir,
            user_box=user_box,
            detect_every_n=args.detect_every_n,
            dilate_pixels=args.dilate,
            write_overlay=not args.no_overlay,
        )
    except SegmentationPipelineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print()
    print("=" * 60)
    print("Skinshift - Character Segmentation Report")
    print("=" * 60)
    print(f"Frames directory : {result.frames_dir}")
    print(f"Masks directory  : {result.masks_dir}")
    print(f"Masks written    : {result.masks_written}")
    print(f"Box source       : {result.box_source}")
    print(f"Avg mask coverage: {result.avg_coverage * 100:.2f}% of frame")
    print(f"Mask manifest    : {result.manifest_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
