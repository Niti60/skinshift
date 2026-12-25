"""Tests for app.audio.audio_extractor (Phase 2 audio preservation)."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from app.audio.audio_extractor import (
    AudioExtractionError,
    NoAudioStreamError,
    extract_audio,
    has_audio_stream,
)


def test_audio_extraction(sample_video_with_audio: Path, tmp_path: Path) -> None:
    out = tmp_path / "audio" / "original_audio.wav"
    result = extract_audio(sample_video_with_audio, out)
    assert out.is_file()
    assert out.stat().st_size > 44  # more than an empty WAV header
    assert result.duration_seconds == pytest.approx(3.0, abs=0.2)
    assert result.sample_rate > 0
    assert result.channels >= 1


def test_audio_wav_format(sample_video_with_audio: Path, tmp_path: Path) -> None:
    out = tmp_path / "original_audio.wav"
    extract_audio(sample_video_with_audio, out)
    with wave.open(str(out), "rb") as wav:
        assert wav.getnframes() > 0
        assert wav.getsampwidth() == 2  # pcm_s16le
        assert wav.getframerate() > 0


def test_audio_timing_preserved(sample_video_with_audio: Path, tmp_path: Path) -> None:
    """WAV duration should match the source audio duration."""
    out = tmp_path / "original_audio.wav"
    result = extract_audio(sample_video_with_audio, out)
    with wave.open(str(out), "rb") as wav:
        wav_duration = wav.getnframes() / wav.getframerate()
    assert wav_duration == pytest.approx(result.duration_seconds, abs=0.3)


def test_no_audio_stream(sample_video: Path, tmp_path: Path) -> None:
    with pytest.raises(NoAudioStreamError):
        extract_audio(sample_video, tmp_path / "x.wav")


def test_has_audio_stream(sample_video_with_audio: Path, sample_video: Path) -> None:
    assert has_audio_stream(sample_video_with_audio) is True
    assert has_audio_stream(sample_video) is False


def test_source_video_unmodified(sample_video_with_audio: Path, tmp_path: Path) -> None:
    before = sample_video_with_audio.read_bytes()
    extract_audio(sample_video_with_audio, tmp_path / "a.wav")
    assert sample_video_with_audio.read_bytes() == before


def test_audio_extraction_missing_file(tmp_path: Path) -> None:
    from app.video.video_loader import VideoNotFoundError

    with pytest.raises(VideoNotFoundError):
        extract_audio(tmp_path / "missing.mp4", tmp_path / "x.wav")


def test_audio_error_hierarchy() -> None:
    from app.video.video_loader import VideoIngestionError

    assert issubclass(NoAudioStreamError, VideoIngestionError)
    assert issubclass(AudioExtractionError, VideoIngestionError)
