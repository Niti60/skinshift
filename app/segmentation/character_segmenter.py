"""Pixel-level character segmentation for GTA V gameplay frames.

Given a reference frame and a character bounding box (auto or
user-provided), produce a binary mask of the character. The box is
refined into a mask by the human segmentation model restricted to the
box region, so the result is pixel-accurate rather than rectangular.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.detection.character_detector import (
    BoundingBox,
    DetectionError,
    _propose_person_mask,
)


class SegmentationError(Exception):
    """Character segmentation failed."""


@dataclass(frozen=True)
class SegmentationResult:
    """Mask produced for one frame."""

    mask: np.ndarray  # uint8, 0 or 255, same HxW as the frame
    box: BoundingBox  # the box the mask was refined from
    coverage: float  # fraction of frame covered by the mask


def segment_character(
    frame: np.ndarray,
    box: BoundingBox | None = None,
    model_name: str = "u2net_human_seg",
    dilate_pixels: int = 2,
) -> SegmentationResult:
    """Segment the character in ``frame``.

    Args:
        frame: BGR image.
        box: Character box. When None, detection runs first.
        model_name: rembg segmentation model.
        dilate_pixels: Grow the mask by N pixels to avoid cutting into
            the character's silhouette.

    Returns:
        SegmentationResult with a 0/255 uint8 mask.

    Raises:
        SegmentationError: If the frame is empty or segmentation yields
            nothing usable.
    """
    if frame is None or frame.size == 0:
        raise SegmentationError("Cannot segment an empty frame")
    height, width = frame.shape[:2]

    if box is None:
        from app.detection.character_detector import detect_character_box

        result = detect_character_box(frame, user_box=None, model_name=model_name)
        box = result.box
    box = box.clipped(width, height)

    proposal = _propose_person_mask(frame, model_name)
    if proposal is None:
        raise SegmentationError("Segmentation model returned an empty mask")

    # Restrict to the character box: the model is a general human
    # segmenter and may include background people. The player is the
    # blob overlapping the box most.
    region = np.zeros_like(proposal)
    region[box.y : box.y + box.height, box.x : box.x + box.width] = 255
    masked = cv2.bitwise_and(proposal, region)

    if cv2.countNonZero(masked) == 0:
        raise SegmentationError(
            "Character box contains no person pixels; adjust the box"
        )

    # Keep only the largest connected component inside the box.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(masked, connectivity=8)
    if count > 1:
        best = max(range(1, count), key=lambda i: stats[i, 4])
        keep = (labels == best).astype(np.uint8) * 255
    else:
        keep = masked

    if dilate_pixels > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * dilate_pixels + 1, 2 * dilate_pixels + 1),
        )
        keep = cv2.dilate(keep, kernel, iterations=1)

    coverage = float(cv2.countNonZero(keep)) / float(width * height)
    return SegmentationResult(mask=keep, box=box, coverage=coverage)
