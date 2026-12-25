"""Tests for app.detection.character_detector.

Uses synthetic frames: a filled rectangle standing in for a person,
so tests run without model downloads or GTA V footage. The model path
is exercised separately (marked slow, skipped when no model cached).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.detection.character_detector import (
    BoundingBox,
    DetectionError,
    detect_character_box,
    load_user_box,
)


def make_frame_with_person(
    width: int = 320,
    height: int = 240,
    person_rect: tuple[int, int, int, int] = (130, 80, 60, 140),
    person_color: tuple[int, int, int] = (40, 40, 200),
    background_color: tuple[int, int, int] = (60, 120, 60),
) -> np.ndarray:
    """BGR frame with a solid 'person' rectangle on a distinct background."""
    frame = np.full((height, width, 3), background_color, dtype=np.uint8)
    x, y, w, h = person_rect
    cv2.rectangle(frame, (x, y), (x + w, y + h), person_color, -1)
    return frame


def test_bounding_box_clipping() -> None:
    box = BoundingBox(x=-10, y=-5, width=50, height=300)
    clipped = box.clipped(width=200, height=200)
    assert clipped.x == 0
    assert clipped.y == 0
    assert clipped.width == 40
    assert clipped.height == 200


def test_bounding_box_outside_frame() -> None:
    box = BoundingBox(x=500, y=500, width=10, height=10)
    with pytest.raises(DetectionError):
        box.clipped(width=200, height=200)


def test_bounding_box_scaling() -> None:
    box = BoundingBox(x=90, y=70, width=60, height=140)
    grown = box.scaled(1.2, 1.2, width=320, height=240)
    assert grown.width >= 60
    assert grown.height >= 140
    assert grown.x >= 0 and grown.y >= 0
    assert grown.x + grown.width <= 320
    assert grown.y + grown.height <= 240


def test_user_box_returns_immediately() -> None:
    frame = make_frame_with_person()
    user_box = BoundingBox(x=100, y=60, width=100, height=170)
    result = detect_character_box(frame, user_box=user_box)
    assert result.source == "user"
    assert result.box == user_box
    assert result.mask is None


def test_user_box_clipped_to_frame() -> None:
    frame = make_frame_with_person()
    user_box = BoundingBox(x=-20, y=-20, width=1000, height=1000)
    result = detect_character_box(frame, user_box=user_box)
    assert result.box.x == 0
    assert result.box.y == 0
    assert result.box.width == 320
    assert result.box.height == 240


def test_empty_frame_rejected() -> None:
    with pytest.raises(DetectionError):
        detect_character_box(np.zeros((0, 0, 3), dtype=np.uint8))


def test_invalid_user_box_rejected() -> None:
    frame = make_frame_with_person()
    with pytest.raises(DetectionError):
        detect_character_box(
            frame, user_box=BoundingBox(x=400, y=400, width=10, height=10)
        )


def test_largest_component_box_unit() -> None:
    from app.detection.character_detector import _largest_component_box

    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (10, 10), (40, 100), 255, -1)  # 31 x 91 = 2821 px
    cv2.rectangle(mask, (100, 100), (110, 110), 255, -1)  # tiny
    box, fill = _largest_component_box(mask)
    assert box is not None
    assert box.width == 31
    assert box.height == 91
    assert fill == pytest.approx(2821 / (31 * 91))


def test_largest_component_too_small_rejected() -> None:
    from app.detection.character_detector import _largest_component_box

    mask = np.zeros((400, 400), dtype=np.uint8)  # 160k px
    cv2.rectangle(mask, (10, 10), (14, 14), 255, -1)  # 25 px
    box, fill = _largest_component_box(mask)
    assert box is None
    assert fill == 0.0


def test_load_user_box_valid(tmp_path: Path) -> None:
    path = tmp_path / "box.json"
    path.write_text(
        json.dumps({"x": 10, "y": 20, "width": 30, "height": 40}), encoding="utf-8"
    )
    box = load_user_box(path)
    assert box == BoundingBox(x=10, y=20, width=30, height=40)


def test_load_user_box_missing(tmp_path: Path) -> None:
    with pytest.raises(DetectionError):
        load_user_box(tmp_path / "missing.json")


def test_load_user_box_bad_fields(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"left": 1, "top": 2}), encoding="utf-8")
    with pytest.raises(DetectionError):
        load_user_box(path)


@pytest.mark.slow
def test_auto_detection_with_model() -> None:
    """Model-based detection; skipped if the model is not cached locally."""
    from pathlib import Path as _Path

    model_cache = _Path.home() / ".rembg" / "models" / "u2net_human_seg"
    if not (model_cache / "u2net_human_seg.onnx").is_file():
        pytest.skip("u2net_human_seg model not cached")
    frame = make_frame_with_person()
    result = detect_character_box(frame, user_box=None)
    assert result.source == "auto"
    assert result.box.area > 0
