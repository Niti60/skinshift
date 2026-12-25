"""Smoke tests for Phase 1: imports, path validation, frame naming."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.processing.frame_extractor import output_frame_path
from app.video.video_loader import UnsupportedFormatError, VideoNotFoundError, validate_video_path


def test_output_frame_path_format() -> None:
    path = output_frame_path(Path("data/frames"), 42)
    assert path == Path("data/frames/frame_000042.png")


def test_validate_video_path_missing_file() -> None:
    with pytest.raises(VideoNotFoundError):
        validate_video_path(Path("does_not_exist.mp4"))


def test_validate_video_path_bad_extension(tmp_path: Path) -> None:
    video = tmp_path / "clip.txt"
    video.write_text("not a video")
    with pytest.raises(UnsupportedFormatError, match="Unsupported video extension"):
        validate_video_path(video)
