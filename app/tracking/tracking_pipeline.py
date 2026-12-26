"""Tracking pipeline: propagate masks across a Phase 2 frame manifest.

Walks frames in manifest order, anchoring with U2-Net once and then
propagating via optical flow. Writes tracking metadata (propagated vs
re-anchored, confidence, lost state) plus inspection overlays.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from app.detection.character_detector import BoundingBox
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
from app.tracking.mask_tracker import MaskTracker, TrackingError


class TrackingPipelineError(Exception):
    """Tracking pipeline failed."""


@dataclass(frozen=True)
class TrackingPipelineResult:
    """Summary of a tracking run."""

    frames_dir: Path
    masks_dir: Path
    manifest_path: Path
    frames_tracked: int
    propagated_frames: int
    reanchored_frames: int
    lost_frames: int
    avg_confidence: float


def _make_segment_fn(model_name: str, dilate_pixels: int):
    def segment(frame) -> SegmentationResult:
        return segment_character(frame, box=None, model_name=model_name, dilate_pixels=dilate_pixels)

    return segment


def run_tracking(
    frames_dir: Path,
    masks_dir: Path,
    model_name: str = "u2net_human_seg",
    dilate_pixels: int = 2,
    write_overlay: bool = True,
    user_box: BoundingBox | None = None,
) -> TrackingPipelineResult:
    """Track and propagate masks across frames listed in the manifest.

    Raises:
        TrackingPipelineError: If frames cannot be read or nothing tracks.
    """
    try:
        frame_manifest = load_manifest(frames_dir / "manifest.json")
    except Exception as exc:
        raise TrackingPipelineError(str(exc)) from exc
    entries = frame_manifest.get("frames", [])
    if not entries:
        raise TrackingPipelineError(f"No frames listed in {frames_dir}/manifest.json")


    def segment_with_user_box(frame) -> SegmentationResult:
        return segment_character(
            frame, box=user_box, model_name=model_name, dilate_pixels=dilate_pixels
        )

    tracker = MaskTracker(segment_with_user_box)

    records: list[MaskRecord] = []
    propagated = 0
    reanchored = 0
    lost = 0
    confidences: list[float] = []

    for position, entry in enumerate(entries):
        index = int(entry["index"])
        timestamp = float(entry["timestamp_seconds"])
        frame_path = frames_dir / str(entry["filename"])
        frame = cv2.imread(str(frame_path))
        if frame is None:
            raise TrackingPipelineError(f"Failed to read frame: {frame_path}")

        if position == 0:
            try:
                state = tracker.anchor(frame, index, timestamp)
            except (SegmentationError, TrackingError) as exc:
                raise TrackingPipelineError(f"Anchor failed on frame {index}: {exc}") from exc
        else:
            try:
                state = tracker.update(frame, index, timestamp)
            except TrackingError as exc:
                raise TrackingPipelineError(f"Frame {index}: {exc}") from exc

        if state.propagated:
            propagated += 1
        elif not state.lost:
            reanchored += 1
        else:
            lost += 1
        confidences.append(state.confidence)

        source = "propagated" if state.propagated else ("lost" if state.lost else "reanchored")
        seg_result = SegmentationResult(
            mask=state.mask, box=state.box, coverage=float((state.mask > 0).mean())
        )
        records.append(
            save_mask(
                result=seg_result,
                frame=frame,
                output_dir=masks_dir,
                index=index,
                timestamp_seconds=timestamp,
                source=source,
                write_overlay=write_overlay,
            )
        )

    if not records:
        raise TrackingPipelineError("No tracked frames were written")

    manifest_path = save_mask_manifest(records, masks_dir)
    return TrackingPipelineResult(
        frames_dir=frames_dir,
        masks_dir=masks_dir,
        manifest_path=manifest_path,
        frames_tracked=len(records),
        propagated_frames=propagated,
        reanchored_frames=reanchored,
        lost_frames=lost,
        avg_confidence=sum(confidences) / len(confidences) if confidences else 0.0,
    )
