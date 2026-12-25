"""Tests for the detection+segmentation pipeline and its CLI.

Synthetic frames stand in for GTA V footage; the human-segmentation
model path is marked slow and skipped when the model isn't cached.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.detection.character_detector import BoundingBox
from app.segmentation.segmentation_pipeline import (
    SegmentationPipelineError,
    run_segmentation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLI = PROJECT_ROOT / "scripts" / "segment_character.py"


def make_frame(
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


def make_frames_dir(tmp_path: Path, n_frames: int = 3) -> Path:
    """Build a Phase 2-style frames dir with synthetic content."""
    frames_dir = tmp_path / "frames" / "synthetic_00000000"
    frames_dir.mkdir(parents=True)
    entries = []
    for i in range(1, n_frames + 1):
        name = f"frame_{i:06d}.png"
        frame = make_frame()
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
    manifest = {
        "video": "synthetic",
        "frame_count": len(entries),
        "frames": entries,
    }
    (frames_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return frames_dir


def test_pipeline_user_box_runs_end_to_end(tmp_path: Path) -> None:
    frames_dir = make_frames_dir(tmp_path)
    masks_dir = tmp_path / "masks" / "synthetic_00000000"
    user_box = BoundingBox(x=125, y=75, width=70, height=150)
    result = run_segmentation(
        frames_dir=frames_dir, masks_dir=masks_dir, user_box=user_box
    )
    assert result.masks_written == 3
    assert result.box_source == "user"
    assert result.manifest_path.is_file()
    assert (masks_dir / "mask_000001.png").is_file()
    assert (masks_dir / "overlay_000001.png").is_file()
    mask = cv2.imread(str(masks_dir / "mask_000001.png"), cv2.IMREAD_GRAYSCALE)
    assert mask is not None
    assert set(np.unique(mask)).issubset({0, 255})


def test_pipeline_mask_manifest_timestamps(tmp_path: Path) -> None:
    frames_dir = make_frames_dir(tmp_path, n_frames=4)
    masks_dir = tmp_path / "masks" / "synthetic_00000000"
    result = run_segmentation(
        frames_dir=frames_dir,
        masks_dir=masks_dir,
        user_box=BoundingBox(125, 75, 70, 150),
    )
    payload = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    stamps = [m["timestamp_seconds"] for m in payload["masks"]]
    assert stamps == pytest.approx([0.0, 0.1, 0.2, 0.3], abs=1e-6)


def test_pipeline_without_user_box_uses_model(tmp_path: Path) -> None:
    """Auto mode needs the model; skip if not cached."""
    model_cache = Path.home() / ".rembg" / "models" / "u2net_human_seg"
    if not (model_cache / "u2net_human_seg.onnx").is_file():
        pytest.skip("u2net_human_seg model not cached")
    frames_dir = make_frames_dir(tmp_path)
    masks_dir = tmp_path / "masks" / "synthetic_00000000"
    result = run_segmentation(frames_dir=frames_dir, masks_dir=masks_dir)
    assert result.masks_written == 3
    assert result.box_source == "auto"


def test_pipeline_missing_manifest(tmp_path: Path) -> None:
    empty = tmp_path / "frames" / "empty_00000000"
    empty.mkdir(parents=True)
    with pytest.raises(SegmentationPipelineError):
        run_segmentation(
            frames_dir=empty,
            masks_dir=tmp_path / "masks" / "empty",
            user_box=BoundingBox(0, 0, 10, 10),
        )


def test_pipeline_no_frames_listed(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames" / "none_00000000"
    frames_dir.mkdir(parents=True)
    (frames_dir / "manifest.json").write_text(
        json.dumps({"frames": []}), encoding="utf-8"
    )
    with pytest.raises(SegmentationPipelineError):
        run_segmentation(
            frames_dir=frames_dir,
            masks_dir=tmp_path / "masks" / "none",
            user_box=BoundingBox(0, 0, 10, 10),
        )


def test_pipeline_corrupt_frame(tmp_path: Path) -> None:
    frames_dir = make_frames_dir(tmp_path, n_frames=1)
    (frames_dir / "frame_000001.png").write_bytes(b"not a png")
    with pytest.raises(SegmentationPipelineError):
        run_segmentation(
            frames_dir=frames_dir,
            masks_dir=tmp_path / "masks" / "synthetic",
            user_box=BoundingBox(125, 75, 70, 150),
        )


def test_cli_missing_args() -> None:
    proc = subprocess.run(
        [sys.executable, str(CLI)], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode != 0


def test_cli_missing_frames_dir(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(CLI), "--frames-dir", str(tmp_path / "nope")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 1
    assert "not found" in (proc.stderr + proc.stdout).lower()


def test_cli_with_user_box(tmp_path: Path) -> None:
    frames_dir = make_frames_dir(tmp_path)
    box_path = tmp_path / "box.json"
    box_path.write_text(
        json.dumps({"x": 125, "y": 75, "width": 70, "height": 150}),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable, str(CLI),
            "--frames-dir", str(frames_dir),
            "--user-box", str(box_path),
            "--no-overlay",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "Masks written" in proc.stdout
    masks_dir = frames_dir.parent.parent / "masks" / frames_dir.name
    assert (masks_dir / "mask_manifest.json").is_file()
    assert (masks_dir / "mask_000001.png").is_file()
