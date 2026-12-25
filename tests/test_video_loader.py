"""Tests for app.video.video_loader (Phase 2 ingestion)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from app.video.video_loader import (
    CorruptedVideoError,
    MAX_DURATION_SECONDS,
    UnsupportedFormatError,
    VideoIngestionError,
    VideoNotFoundError,
    VideoTooLongError,
    read_video_info,
    validate_video_path,
)


def test_valid_video_ingestion(sample_video: Path) -> None:
    info = read_video_info(sample_video)
    assert info.path == sample_video.resolve()
    assert info.width == 64
    assert info.height == 48
    assert info.fps == pytest.approx(10.0, abs=0.5)
    assert info.duration_seconds == pytest.approx(3.0, abs=0.2)
    assert 25 <= info.frame_count <= 35
    assert info.codec == "mpeg4"
    assert info.audio is None
    assert info.is_variable_frame_rate is False


def test_missing_input_file(tmp_path: Path) -> None:
    with pytest.raises(VideoNotFoundError):
        read_video_info(tmp_path / "does_not_exist.mp4")


def test_directory_instead_of_file(tmp_path: Path) -> None:
    with pytest.raises(VideoNotFoundError):
        read_video_info(tmp_path)


def test_unsupported_format(unsupported_video: Path) -> None:
    with pytest.raises(UnsupportedFormatError):
        read_video_info(unsupported_video)


def test_duration_exceeds_limit(long_video: Path) -> None:
    with pytest.raises(VideoTooLongError) as exc_info:
        read_video_info(long_video)
    assert "30" in str(exc_info.value)
    assert MAX_DURATION_SECONDS == 30.0


def test_exactly_at_limit_accepted(tmp_video_dir: Path) -> None:
    """A clip right at the 30s cap must be accepted (boundary check)."""
    from tests.conftest import make_video

    video = make_video(tmp_video_dir / "exact30.mp4", duration=30.0)
    info = read_video_info(video)
    assert info.duration_seconds <= MAX_DURATION_SECONDS + 0.5


def test_corrupted_video_rejected(corrupted_video: Path) -> None:
    with pytest.raises(CorruptedVideoError):
        read_video_info(corrupted_video)


def test_validate_video_path_returns_resolved(sample_video: Path) -> None:
    resolved = validate_video_path(sample_video)
    assert resolved.is_absolute()
    assert resolved == sample_video.resolve()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows ACLs do not honor POSIX read-permission bits",
)
def test_validate_video_path_unreadable(tmp_path: Path) -> None:
    import os
    import stat

    video = tmp_path / "noread.mp4"
    video.write_bytes(b"\x00" * 64)
    os.chmod(video, stat.S_IWRITE)  # remove read bit (POSIX semantics)
    try:
        with pytest.raises(VideoNotFoundError):
            validate_video_path(video)
    finally:
        os.chmod(video, stat.S_IREAD | stat.S_IWRITE)


def test_video_with_audio_metadata(sample_video_with_audio: Path) -> None:
    info = read_video_info(sample_video_with_audio)
    assert info.audio is not None
    assert info.audio.sample_rate > 0
    assert info.audio.channels >= 1


def test_extension_case_insensitive(tmp_video_dir: Path) -> None:
    """Uppercase .MP4 extension must be accepted like .mp4.

    Windows is case-insensitive, so 'upper.mp4' and 'upper.MP4' collide;
    generate directly under the uppercase name instead of renaming.
    """
    from tests.conftest import make_video

    renamed = tmp_video_dir / "upper.MP4"
    make_video(renamed, duration=1.0)
    info = read_video_info(renamed)
    assert info.width == 64


def test_ingestion_error_hierarchy() -> None:
    for exc_cls in (
        VideoNotFoundError,
        UnsupportedFormatError,
        VideoTooLongError,
        CorruptedVideoError,
    ):
        assert issubclass(exc_cls, VideoIngestionError)
