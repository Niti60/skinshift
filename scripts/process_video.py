"""CLI: process one gameplay video (frame extraction + optional audio).

Usage:
    python scripts/process_video.py --input data/input/gameplay.mp4
    python scripts/process_video.py --input clip.mp4 --interval 1 --max-frames 300 --extract-audio
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a script from the project root or anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.audio.audio_extractor import AudioExtractionError, NoAudioStreamError  # noqa: E402
from app.processing.pipeline import PipelineResult, process_video  # noqa: E402
from app.video.video_loader import VideoIngestionError  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract frames (and optionally audio) from GTA V gameplay footage."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the input video (MP4, MOV, MKV; max 30 seconds).",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=1,
        help="Keep every Nth frame (default: 1 = all frames).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to extract (default: no limit).",
    )
    parser.add_argument(
        "--extract-audio",
        action="store_true",
        help="Also extract the original audio track to WAV (when present).",
    )
    return parser


def print_report(result: PipelineResult) -> None:
    info = result.info
    print()
    print("=" * 60)
    print("Skinshift - Video Processing Report")
    print("=" * 60)
    print(f"Input file        : {info.path}")
    print(f"Resolution        : {info.width}x{info.height}")
    print(f"FPS               : {info.fps:.3f} (avg {info.avg_fps or 0:.3f})")
    vfr = "yes" if info.is_variable_frame_rate else "no"
    print(f"Variable rate     : {vfr}")
    print(f"Frame count       : {info.frame_count}")
    print(f"Duration          : {info.duration_seconds:.3f}s")
    print(f"Codec             : {info.codec}")
    print(f"Audio stream      : {'yes (' + info.audio.codec + ')' if info.audio else 'no'}")
    print("-" * 60)
    validation = "VALID"
    print(f"Validation        : {validation}")
    print(f"Frames extracted  : {result.frames.frames_written}"
          + (f" (truncated at {result.frames.max_frames})" if result.frames.truncated else ""))
    print(f"Frames directory  : {result.frames.output_dir}")
    print(f"Manifest          : {result.frames.manifest_path}")
    if result.audio is not None:
        print(
            f"Audio extracted   : yes ({result.audio.sample_rate} Hz, "
            f"{result.audio.channels} ch, {result.audio.duration_seconds:.3f}s)"
        )
        print(f"Audio file        : {result.audio.output_path}")
    elif result.audio_skipped:
        print("Audio extracted   : skipped (no audio stream in source)")
    else:
        print("Audio extracted   : not requested")
    print(f"Processing dir    : {result.processing_dir}")
    print("=" * 60)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        result = process_video(
            input_path=args.input,
            data_root=DATA_ROOT,
            interval=args.interval,
            max_frames=args.max_frames,
            extract_audio_track=args.extract_audio,
        )
    except VideoIngestionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (AudioExtractionError, NoAudioStreamError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
