"""Mask persistence: PNG masks with a timestamp manifest, plus overlays.

Layout per video:
    data/masks/<video_id>/mask_000001.png
    data/masks/<video_id>/overlay_000001.png
    data/masks/<video_id>/mask_manifest.json

Mask PNGs are 8-bit binary (0 / 255), frame-sized. Overlays tint the
masked region so a human can eyeball mask quality per frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.detection.character_detector import BoundingBox
from app.segmentation.character_segmenter import SegmentationResult

MASK_FILENAME_TEMPLATE = "mask_{:06d}.png"
OVERLAY_FILENAME_TEMPLATE = "overlay_{:06d}.png"
MANIFEST_FILENAME = "mask_manifest.json"

# Overlay tint (BGR): semi-transparent green.
OVERLAY_COLOR = (0, 255, 0)
OVERLAY_ALPHA = 0.4


@dataclass(frozen=True)
class MaskRecord:
    """One frame's mask entry in the manifest."""

    index: int
    timestamp_seconds: float
    filename: str
    overlay_filename: str
    box: BoundingBox
    coverage: float
    source: str  # "auto" or "user"


def save_mask(
    result: SegmentationResult,
    frame: np.ndarray,
    output_dir: Path,
    index: int,
    timestamp_seconds: float,
    source: str = "auto",
    write_overlay: bool = True,
) -> MaskRecord:
    """Write one mask (and optionally its overlay) and return the record.

    Raises:
        OSError: If writing fails (propagates from cv2.imwrite).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_filename = MASK_FILENAME_TEMPLATE.format(index)
    mask_path = output_dir / mask_filename
    if not cv2.imwrite(str(mask_path), result.mask):
        raise OSError(f"Failed to write mask: {mask_path}")

    overlay_filename = ""
    if write_overlay:
        overlay_filename = OVERLAY_FILENAME_TEMPLATE.format(index)
        overlay = make_overlay(frame, result.mask)
        overlay_path = output_dir / overlay_filename
        if not cv2.imwrite(str(overlay_path), overlay):
            raise OSError(f"Failed to write overlay: {overlay_path}")

    return MaskRecord(
        index=index,
        timestamp_seconds=timestamp_seconds,
        filename=mask_filename,
        overlay_filename=overlay_filename,
        box=result.box,
        coverage=result.coverage,
        source=source,
    )


def make_overlay(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blend a green tint over masked pixels for visual inspection."""
    tinted = frame.copy()
    tinted[mask > 0] = OVERLAY_COLOR
    return cv2.addWeighted(tinted, OVERLAY_ALPHA, frame, 1.0 - OVERLAY_ALPHA, 0.0)


def save_mask_manifest(records: list[MaskRecord], output_dir: Path) -> Path:
    """Write mask_manifest.json listing every frame's mask."""
    manifest = {
        "mask_count": len(records),
        "masks": [
            {
                "index": r.index,
                "timestamp_seconds": r.timestamp_seconds,
                "filename": r.filename,
                "overlay_filename": r.overlay_filename,
                "box": {
                    "x": r.box.x,
                    "y": r.box.y,
                    "width": r.box.width,
                    "height": r.box.height,
                },
                "coverage": r.coverage,
                "source": r.source,
            }
            for r in records
        ],
    }
    path = output_dir / MANIFEST_FILENAME
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def load_mask_manifest(manifest_path: Path) -> list[MaskRecord]:
    """Read a mask manifest back into records.

    Raises:
        OSError: If the manifest is missing or malformed.
    """
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OSError(f"Failed to read mask manifest {manifest_path}: {exc}") from exc
    records: list[MaskRecord] = []
    for entry in payload.get("masks", []):
        box_raw = entry["box"]
        records.append(
            MaskRecord(
                index=int(entry["index"]),
                timestamp_seconds=float(entry["timestamp_seconds"]),
                filename=str(entry["filename"]),
                overlay_filename=str(entry.get("overlay_filename", "")),
                box=BoundingBox(
                    x=int(box_raw["x"]),
                    y=int(box_raw["y"]),
                    width=int(box_raw["width"]),
                    height=int(box_raw["height"]),
                ),
                coverage=float(entry["coverage"]),
                source=str(entry.get("source", "auto")),
            )
        )
    return records
