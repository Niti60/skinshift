"""Tests for app.processing.pipeline and scripts/process_video.py CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.processing.pipeline import process_video, video_id
from app.video.video_loader import VideoNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLI = PROJECT_ROOT / "scripts" / "process_video.py"


def test_video_id_stable_and_sanitized(sample_video: Path) -> None:
    vid = video_id(sample_video)
    assert vid == video_id(sample_video)  # deterministic
    assert " " not in vid
    assert len(vid) > 8


def test_pipeline_frames_only(sample_video: Path, data_root: Path) -> None:
    result = process_video(sample_video, data_root)
    assert result.frames.frames_written > 0
    assert result.audio is None
    assert result.audio_skipped is False
    assert result.frames.manifest_path.is_file()
    assert result.processing_dir == data_root / "frames" / video_id(sample_video)


def test_pipeline_with_audio(sample_video_with_audio: Path, data_root: Path) -> None:
    result = process_video(sample_video_with_audio, data_root, extract_audio_track=True)
    assert result.audio is not None
    assert result.audio.output_path.is_file()
    assert result.audio.output_path == (
        data_root / "audio" / video_id(sample_video_with_audio) / "original_audio.wav"
    )


def test_pipeline_audio_skipped_when_absent(sample_video: Path, data_root: Path) -> None:
    result = process_video(sample_video, data_root, extract_audio_track=True)
    assert result.audio is None
    assert result.audio_skipped is True


def test_pipeline_invalid_video(tmp_path: Path, data_root: Path) -> None:
    with pytest.raises(VideoNotFoundError):
        process_video(tmp_path / "nope.mp4", data_root)


def test_pipeline_respects_interval_and_max(sample_video: Path, data_root: Path) -> None:
    result = process_video(
        sample_video, data_root, interval=2, max_frames=4, extract_audio_track=False
    )
    assert result.frames.frames_written == 4
    assert result.frames.truncated is True


def test_cli_missing_args() -> None:
    proc = subprocess.run(
        [sys.executable, str(CLI)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0


def test_cli_missing_file(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(CLI), "--input", str(tmp_path / "missing.mp4")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 1
    assert "not found" in (proc.stderr + proc.stdout).lower()


def test_cli_success(sample_video: Path, tmp_path: Path) -> None:
    out_root = tmp_path / "data"
    out_root.mkdir()
    proc = subprocess.run(
        [
            sys.executable, str(CLI),
            "--input", str(sample_video),
            "--interval", "1",
            "--max-frames", "10",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    combined = proc.stdout + proc.stderr
    assert "Video Processing Report" in combined
    assert "Frames extracted" in combined


def test_cli_success_with_audio(sample_video_with_audio: Path) -> None:
    out_root = PROJECT_ROOT / "data"
    proc = subprocess.run(
        [
            sys.executable, str(CLI),
            "--input", str(sample_video_with_audio),
            "--extract-audio",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "Audio extracted   : yes" in proc.stdout
    # Clean up generated artifacts so the repo stays clean.
    import shutil

    vid = video_id(sample_video_with_audio)
    shutil.rmtree(out_root / "frames" / vid, ignore_errors=True)
    shutil.rmtree(out_root / "audio" / vid, ignore_errors=True)


def test_cli_rejects_long_video(long_video: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(CLI), "--input", str(long_video)],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(PROJECT_ROOT),
    )
    assert proc.returncode == 1
    assert "exceeds" in (proc.stderr + proc.stdout)
