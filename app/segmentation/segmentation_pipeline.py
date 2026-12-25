"""Detection + segmentation pipeline over extracted frames.

Reads a frame manifest written by Phase 2 extraction, detects/segments
the character per frame, writes masks + overlays + a mask manifest.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from app.detection.character_detector import (
    BoundingBox,
    DetectionError,
    detect_character_box,
)
from app.processing.frame_extractor import load_manifest
from app.segmentation.character_segmenter import (
    SegmentationError,
    SegmentationResult,
    segment_character,
)
from app.segmentation.mask_store import (
    MaskRecord,
    save_mask,
    save_mask_manifest,
)


class SegmentationPipelineError(Exception):
    """Detection/segmentation pipeline failed."""


@dataclass(frozen=True)
class SegmentationPipelineResult:
    """Summary of a detection+segmentation run."""

    frames_dir: Path
    masks_dir: Path
    manifest_path: Path
    masks_written: int
    box_source: str  # "auto", "user", or "mixed"
    avg_coverage: float


def run_segmentation(
    frames_dir: Path,
    masks_dir: Path,
    user_box: BoundingBox | None = None,
    detect_every_n: int = 30,
    dilate_pixels: int = 2,
    write_overlay: bool = True,
) -> SegmentationPipelineResult:
    """Segment the character across frames listed in frames_dir/manifest.json.

    Args:
        frames_dir: Directory with frame_XXXXXX.png + manifest.json.
        masks_dir: Output directory for masks, overlays, manifest.
        user_box: Fixed box used for every frame when given.
        detect_every_n: Re-run detection every N frames when no user box
            is given (the character moves; the box must follow).
        dilate_pixels: Mask dilation passed to segment_character.
        write_overlay: Also write inspection overlays.

    Raises:
        SegmentationPipelineError: If the frame manifest is missing or
            no frames can be segmented.
    """
    try:
        frame_manifest = load_manifest(frames_dir / "manifest.json")
    except Exception as exc:
        raise SegmentationPipelineError(str(exc)) from exc
    entries = frame_manifest.get("frames", [])
    if not entries:
        raise SegmentationPipelineError(f"No frames listed in {frames_dir}/manifest.json")

    records: list[MaskRecord] = []
    sources: set[str] = set()
    current_box: BoundingBox | None = user_box
    segmented = 0

    for position, entry in enumerate(entries):
        index = int(entry["index"])
        timestamp = float(entry["timestamp_seconds"])
        filename = str(entry["filename"])
        frame_path = frames_dir / filename
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise SegmentationPipelineError(f"Failed to read frame: {frame_path}")

        # Detection policy: user box wins when given; otherwise detect
        # on the first frame and every Nth frame after, reusing the box
        # between detections so we segment every frame regardless.
        if user_box is None and (position % detect_every_n == 0 or current_box is None):
            try:
                detection = detect_character_box(frame, user_box=None)
                current_box = detection.box
            except DetectionError:
                # Keep the previous box; if none exists yet, re-raise.
                if current_box is None:
                    raise SegmentationPipelineError(
                        f"Detection failed on frame {index} and no user box was given"
                    ) from None

        try:
            result = segment_character(
                frame,
                box=current_box,
                dilate_pixels=dilate_pixels,
            )
        except SegmentationError as exc:
            raise SegmentationPipelineError(f"Frame {index}: {exc}") from exc

        source = "user" if user_box is not None else "auto"
        sources.add(source)
        records.append(
            save_mask(
                result=result,
                frame=frame,
                output_dir=masks_dir,
                index=index,
                timestamp_seconds=timestamp,
                source=source,
                write_overlay=write_overlay,
            )
        )
        segmented += 1

    if segmented == 0:
        raise SegmentationPipelineError("No masks were written")

    manifest_path = save_mask_manifest(records, masks_dir)
    avg_coverage = sum(r.coverage for r in records) / len(records)
    box_source = sources.pop() if len(sources) == 1 else "mixed"
    return SegmentationPipelineResult(
        frames_dir=frames_dir,
        masks_dir=masks_dir,
        manifest_path=manifest_path,
        masks_written=segmented,
        box_source=box_source,
        avg_coverage=avg_coverage,
    )
