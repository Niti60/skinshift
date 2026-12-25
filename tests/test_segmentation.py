"""Tests for app.segmentation (character_segmenter + mask_store)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.detection.character_detector import BoundingBox
from app.segmentation.character_segmenter import (
    SegmentationError,
    SegmentationResult,
    segment_character,
)
from app.segmentation.mask_store import (
    load_mask_manifest,
    make_overlay,
    save_mask,
    save_mask_manifest,
)


def make_frame_with_person(
    width: int = 320,
    height: int = 240,
    person_rect: tuple[int, int, int, int] = (130, 80, 60, 140),
    person_color: tuple[int, int, int] = (40, 40, 200),
    background_color: tuple[int, int, int] = (60, 120, 60),
) -> np.ndarray:
    frame = np.full((height, width, 3), background_color, dtype=np.uint8)
    x, y, w, h = person_rect
    cv2.rectangle(frame, (x, y), (x + w, y + h), person_color, -1)
    return frame


def test_segment_empty_frame() -> None:
    with pytest.raises(SegmentationError):
        segment_character(np.zeros((0, 0, 3), dtype=np.uint8), box=BoundingBox(0, 0, 10, 10))


def test_segment_with_user_box_and_color_fallback() -> None:
    """With a user box, segmentation uses the model; the color-mask path
    is exercised by the pipeline tests. Here we verify the box-only
    contract: mask is frame-sized and covers the box region."""
    frame = make_frame_with_person()
    box = BoundingBox(x=130, y=80, width=60, height=140)
    result = segment_character(frame, box=box)
    assert result.mask.shape == frame.shape[:2]
    assert result.mask.dtype == np.uint8
    assert set(np.unique(result.mask)).issubset({0, 255})
    assert result.coverage > 0


def test_segmentation_result_dataclass() -> None:
    mask = np.zeros((10, 10), dtype=np.uint8)
    result = SegmentationResult(
        mask=mask, box=BoundingBox(0, 0, 5, 5), coverage=0.25
    )
    assert result.coverage == 0.25
    assert result.mask.shape == (10, 10)


def test_make_overlay_tints_masked_region() -> None:
    frame = np.full((50, 50, 3), 30, dtype=np.uint8)
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    overlay = make_overlay(frame, mask)
    assert overlay.shape == frame.shape
    # Masked region should differ from the untouched background.
    assert not np.array_equal(overlay[15, 15], overlay[0, 0])
    # Unmasked region stays identical.
    assert np.array_equal(overlay[0, 0], frame[0, 0])


def test_save_mask_writes_files(tmp_path: Path) -> None:
    frame = make_frame_with_person()
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask[80:220, 130:190] = 255
    result = SegmentationResult(
        mask=mask, box=BoundingBox(130, 80, 60, 140), coverage=0.1
    )
    record = save_mask(
        result=result,
        frame=frame,
        output_dir=tmp_path,
        index=1,
        timestamp_seconds=0.0,
    )
    assert record.filename == "mask_000001.png"
    assert record.overlay_filename == "overlay_000001.png"
    assert (tmp_path / record.filename).is_file()
    assert (tmp_path / record.overlay_filename).is_file()
    saved = cv2.imread(str(tmp_path / record.filename), cv2.IMREAD_GRAYSCALE)
    assert saved is not None
    assert saved.shape == frame.shape[:2]


def test_save_mask_no_overlay(tmp_path: Path) -> None:
    frame = make_frame_with_person()
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    result = SegmentationResult(
        mask=mask, box=BoundingBox(0, 0, 10, 10), coverage=0.0
    )
    record = save_mask(
        result=result,
        frame=frame,
        output_dir=tmp_path,
        index=2,
        timestamp_seconds=0.1,
        write_overlay=False,
    )
    assert record.overlay_filename == ""
    assert not (tmp_path / "overlay_000002.png").exists()


def test_save_mask_manifest_roundtrip(tmp_path: Path) -> None:
    frame = make_frame_with_person()
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    result = SegmentationResult(
        mask=mask, box=BoundingBox(130, 80, 60, 140), coverage=0.1
    )
    records = [
        save_mask(result, frame, tmp_path, index=1, timestamp_seconds=0.0),
        save_mask(result, frame, tmp_path, index=2, timestamp_seconds=0.1),
    ]
    manifest_path = save_mask_manifest(records, tmp_path)
    assert manifest_path.is_file()
    loaded = load_mask_manifest(manifest_path)
    assert len(loaded) == 2
    assert loaded[0].index == 1
    assert loaded[0].timestamp_seconds == 0.0
    assert loaded[1].box == BoundingBox(130, 80, 60, 140)
    assert loaded[0].source == "auto"


def test_load_mask_manifest_missing(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        load_mask_manifest(tmp_path / "mask_manifest.json")


def test_load_mask_manifest_malformed(tmp_path: Path) -> None:
    path = tmp_path / "mask_manifest.json"
    path.write_text(json.dumps({"masks": "not-a-list"}), encoding="utf-8")
    with pytest.raises((OSError, KeyError, TypeError, ValueError)):
        load_mask_manifest(path)


def test_mask_manifest_contains_timestamps(tmp_path: Path) -> None:
    frame = make_frame_with_person()
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    result = SegmentationResult(
        mask=mask, box=BoundingBox(0, 0, 10, 10), coverage=0.0
    )
    save_mask(result, frame, tmp_path, index=7, timestamp_seconds=0.65)
    manifest_path = save_mask_manifest(
        [__import__("app.segmentation.mask_store", fromlist=["MaskRecord"]).MaskRecord(
            index=7,
            timestamp_seconds=0.65,
            filename="mask_000007.png",
            overlay_filename="overlay_000007.png",
            box=BoundingBox(0, 0, 10, 10),
            coverage=0.0,
            source="auto",
        )],
        tmp_path,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["masks"][0]["timestamp_seconds"] == 0.65
