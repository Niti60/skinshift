"""Tests for app.tracking.mask_tracker and the tracking pipeline.

Synthetic frames: a solid rectangle subject moving over a distinct
background, with occlusion and position changes. Model-dependent tests
are marked slow and skipped when the model isn't cached.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.detection.character_detector import BoundingBox
from app.segmentation.character_segmenter import SegmentationError, SegmentationResult
from app.tracking.mask_tracker import MaskTracker, TrackingError, _mask_to_box
from app.tracking.tracking_pipeline import (
    TrackingPipelineError,
    run_tracking,
)


def make_frame(
    subject_rect: tuple[int, int, int, int],
    width: int = 320,
    height: int = 240,
    subject_color: tuple[int, int, int] = (40, 40, 200),
    background_color: tuple[int, int, int] = (60, 120, 60),
    occluder_rect: tuple[int, int, int, int] | None = None,
    seed: int = 0,
) -> np.ndarray:
    """BGR frame with a textured rectangular subject and optional occluder.

    The subject carries deterministic noise texture so optical flow has
    gradients to track (real gameplay frames are textured; a flat
    rectangle is a degenerate case for any flow algorithm).
    """
    frame = np.full((height, width, 3), background_color, dtype=np.uint8)
    x, y, w, h = subject_rect
    rng = np.random.default_rng(seed)
    texture = rng.integers(-25, 25, size=(h, w, 1), dtype=np.int16)
    patch = np.clip(np.array(subject_color, dtype=np.int16) + texture, 0, 255).astype(np.uint8)
    frame[y : y + h, x : x + w] = patch
    if occluder_rect is not None:
        ox, oy, ow, oh = occluder_rect
        cv2.rectangle(frame, (ox, oy), (ox + ow, oy + oh), (10, 10, 10), -1)
    return frame


class FakeSegmenter:
    """Deterministic stand-in for the U2-Net segmenter.

    Segments the subject by its known color (blue-dominant), so tests
    exercise tracking logic without the model.
    """

    def __call__(self, frame: np.ndarray, **kwargs) -> SegmentationResult:
        b, g, r = frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]
        # Subject is red (BGR ~ 40,40,200); occluder is near-black.
        mask = ((r > 150) & (g < 100) & (b < 100)).astype(np.uint8) * 255
        if mask.max() == 0:
            raise SegmentationError("no subject found")
        box = _mask_to_box(mask)
        coverage = float((mask > 0).mean())
        return SegmentationResult(mask=mask, box=box, coverage=coverage)


# --- Unit tests for MaskTracker ---


def test_update_before_anchor_raises() -> None:
    tracker = MaskTracker(FakeSegmenter())
    frame = make_frame((10, 10, 20, 40))
    with pytest.raises(TrackingError):
        tracker.update(frame, 1, 0.0)


def test_empty_frame_raises() -> None:
    tracker = MaskTracker(FakeSegmenter())
    tracker.anchor(make_frame((10, 10, 20, 40)), 0, 0.0)
    with pytest.raises(TrackingError):
        tracker.update(np.zeros((0, 0, 3), dtype=np.uint8), 1, 0.1)


def test_anchor_returns_full_confidence() -> None:
    tracker = MaskTracker(FakeSegmenter())
    state = tracker.anchor(make_frame((10, 10, 20, 40)), 0, 0.0)
    assert state.propagated is False
    assert state.confidence == 1.0
    assert state.lost is False
    assert state.index == 0


def test_static_subject_tracks_with_high_confidence() -> None:
    tracker = MaskTracker(FakeSegmenter())
    tracker.anchor(make_frame((100, 80, 60, 140)), 0, 0.0)
    state = tracker.update(make_frame((100, 80, 60, 140)), 1, 0.1)
    assert state.propagated is True
    assert state.confidence >= 0.5
    assert state.lost is False
    assert state.mask.shape == (240, 320)


def test_moving_subject_box_follows() -> None:
    tracker = MaskTracker(FakeSegmenter())
    tracker.anchor(make_frame((100, 80, 60, 140)), 0, 0.0)
    # Move subject 15 px right over one frame.
    state = tracker.update(make_frame((115, 80, 60, 140)), 1, 0.1)
    assert state.propagated is True
    assert state.box.x >= 105  # moved right from 100
    assert state.box.width > 0


def test_large_jump_triggers_reanchor() -> None:
    tracker = MaskTracker(FakeSegmenter())
    tracker.anchor(make_frame((10, 10, 60, 140)), 0, 0.0)
    # Teleport the subject far away; flow can't follow.
    state = tracker.update(make_frame((250, 80, 60, 140)), 1, 0.1)
    # Either re-anchored at the new spot, or reported lost.
    if not state.lost:
        assert state.box.x > 200


def test_mask_to_box_tight() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:50, 30:60] = 255
    box = _mask_to_box(mask)
    assert box == BoundingBox(x=30, y=20, width=30, height=30)


def test_mask_to_box_empty() -> None:
    box = _mask_to_box(np.zeros((50, 50), dtype=np.uint8))
    assert box.width == 0 and box.height == 0


def test_temporal_smooth_preserves_core() -> None:
    tracker = MaskTracker(FakeSegmenter())
    mask_a = np.zeros((50, 50), dtype=np.uint8)
    mask_a[10:40, 10:40] = 255
    tracker._state.recent_masks.clear()
    tracker._state.recent_masks.append(mask_a)
    smoothed = tracker._temporal_smooth(mask_a.copy())
    # Core of the mask survives smoothing.
    assert smoothed[25, 25] == 255


def test_temporal_smooth_removes_transient() -> None:
    tracker = MaskTracker(FakeSegmenter())
    tracker._state.recent_masks.clear()
    stable = np.zeros((50, 50), dtype=np.uint8)
    stable[10:40, 10:40] = 255
    tracker._state.recent_masks.append(stable)
    tracker._state.recent_masks.append(stable)
    # One-frame glitch blob.
    glitch = stable.copy()
    glitch[45:49, 45:49] = 255
    smoothed = tracker._temporal_smooth(glitch)
    assert smoothed[47, 47] == 0  # glitch removed
    assert smoothed[25, 25] == 255  # core kept


# --- Pipeline tests ---


def make_frames_dir(
    tmp_path: Path,
    subject_path: list[tuple[int, int, int, int]],
    occlusion_at: int | None = None,
) -> Path:
    frames_dir = tmp_path / "frames" / "synthetic_00000000"
    frames_dir.mkdir(parents=True)
    entries = []
    for i, rect in enumerate(subject_path, start=1):
        occluder = (0, 0, 320, 240) if occlusion_at == i else None
        frame = make_frame(rect, occluder_rect=occluder)
        name = f"frame_{i:06d}.png"
        cv2.imwrite(str(frames_dir / name), frame)
        entries.append(
            {
                "index": i,
                "timestamp_seconds": (i - 1) * 0.1,
                "width": 320,
                "height": 240,
                "filename": name,
            }
        )
    (frames_dir / "manifest.json").write_text(
        json.dumps({"frame_count": len(entries), "frames": entries}), encoding="utf-8"
    )
    return frames_dir


def test_pipeline_tracks_moving_subject(tmp_path: Path) -> None:
    import app.tracking.tracking_pipeline as tp

    subject_path = [(100 + i * 5, 80, 60, 140) for i in range(6)]
    frames_dir = make_frames_dir(tmp_path, subject_path)
    masks_dir = tmp_path / "masks" / "synthetic_00000000"

    original_segment = tp.segment_character
    tp.segment_character = FakeSegmenter()
    try:
        result = run_tracking(frames_dir=frames_dir, masks_dir=masks_dir)
    finally:
        tp.segment_character = original_segment

    assert result.frames_tracked == 6
    assert result.propagated_frames + result.reanchored_frames == 6
    assert result.lost_frames == 0
    assert (masks_dir / "mask_000001.png").is_file()
    manifest = json.loads((masks_dir / "mask_manifest.json").read_text())
    stamps = [m["timestamp_seconds"] for m in manifest["masks"]]
    assert stamps == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], abs=1e-9)


def test_pipeline_preserves_frame_indices(tmp_path: Path) -> None:
    import app.tracking.tracking_pipeline as tp

    subject_path = [(100, 80, 60, 140)] * 5
    frames_dir = make_frames_dir(tmp_path, subject_path)
    masks_dir = tmp_path / "masks" / "synthetic_00000000"

    original_segment = tp.segment_character
    tp.segment_character = FakeSegmenter()
    try:
        result = run_tracking(frames_dir=frames_dir, masks_dir=masks_dir)
    finally:
        tp.segment_character = original_segment

    manifest = json.loads(result.manifest_path.read_text())
    indices = [m["index"] for m in manifest["masks"]]
    assert indices == [1, 2, 3, 4, 5]


def test_pipeline_missing_manifest(tmp_path: Path) -> None:
    empty = tmp_path / "frames" / "empty_00000000"
    empty.mkdir(parents=True)
    with pytest.raises(TrackingPipelineError):
        run_tracking(frames_dir=empty, masks_dir=tmp_path / "masks" / "e")


def test_pipeline_no_frames(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames" / "none_00000000"
    frames_dir.mkdir(parents=True)
    (frames_dir / "manifest.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    with pytest.raises(TrackingPipelineError):
        run_tracking(frames_dir=frames_dir, masks_dir=tmp_path / "masks" / "n")


def test_pipeline_corrupt_frame(tmp_path: Path) -> None:
    subject_path = [(100, 80, 60, 140)] * 3
    frames_dir = make_frames_dir(tmp_path, subject_path)
    (frames_dir / "frame_000002.png").write_bytes(b"not a png")
    import app.tracking.tracking_pipeline as tp

    original_segment = tp.segment_character
    tp.segment_character = FakeSegmenter()
    try:
        with pytest.raises(TrackingPipelineError):
            run_tracking(frames_dir=frames_dir, masks_dir=tmp_path / "masks" / "c")
    finally:
        tp.segment_character = original_segment


@pytest.mark.slow
def test_pipeline_with_real_model_on_synthetic_motion(tmp_path: Path) -> None:
    """End-to-end with the real U2-Net on a synthetic moving subject."""
    model_cache = Path.home() / ".rembg" / "models" / "u2net_human_seg"
    if not (model_cache / "u2net_human_seg.onnx").is_file():
        pytest.skip("u2net_human_seg model not cached")

    # A tall blue rectangle roughly person-shaped on a green background.
    subject_path = [(130 + i * 3, 80, 60, 140) for i in range(4)]
    frames_dir = make_frames_dir(tmp_path, subject_path)
    masks_dir = tmp_path / "masks" / "synthetic_00000000"

    result = run_tracking(
        frames_dir=frames_dir,
        masks_dir=masks_dir,
        dilate_pixels=2,
        write_overlay=False,
    )
    assert result.frames_tracked == 4
    assert result.lost_frames == 0
    assert result.propagated_frames + result.reanchored_frames == 4
