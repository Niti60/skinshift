"""Shared fixtures: synthetic videos generated with FFmpeg.

No GTA V footage is required; every test uses generated clips.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from app.video.video_loader import ffmpeg_binary

# Default synthetic clip geometry: small and fast to encode.
WIDTH = 64
HEIGHT = 48
FPS = 10


def _run_ffmpeg(args: list[str]) -> None:
    result = subprocess.run(
        [str(ffmpeg_binary()), "-nostdin", *args],
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        tail = (result.stderr or "").strip().splitlines()
        detail = tail[-1] if tail else "unknown error"
        raise RuntimeError(f"FFmpeg fixture generation failed: {detail}")


def make_video(
    path: Path,
    duration: float = 3.0,
    width: int = WIDTH,
    height: int = HEIGHT,
    fps: int = FPS,
    with_audio: bool = False,
    audio_codec: str = "aac",
) -> Path:
    """Generate a synthetic test clip (moving color bars via testsrc)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    video_src = f"testsrc=duration={duration}:size={width}x{height}:rate={fps}"
    if with_audio:
        audio_src = f"sine=frequency=440:duration={duration}"
        _run_ffmpeg(
            [
                "-f", "lavfi", "-i", video_src,
                "-f", "lavfi", "-i", audio_src,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "mpeg4", "-qscale:v", "10",
                "-c:a", audio_codec, "-b:a", "64k",
                "-shortest", "-y", str(path),
            ]
        )
    else:
        _run_ffmpeg(
            [
                "-f", "lavfi", "-i", video_src,
                "-c:v", "mpeg4", "-qscale:v", "10",
                "-y", str(path),
            ]
        )
    return path


@pytest.fixture()
def tmp_video_dir(tmp_path: Path) -> Path:
    """Directory for synthetic clips, cleaned up automatically by tmp_path."""
    return tmp_path


@pytest.fixture()
def sample_video(tmp_video_dir: Path) -> Path:
    """3-second 64x48 silent clip."""
    return make_video(tmp_video_dir / "sample.mp4", duration=3.0)


@pytest.fixture()
def sample_video_with_audio(tmp_video_dir: Path) -> Path:
    """3-second clip with an AAC audio track."""
    return make_video(tmp_video_dir / "sample_av.mp4", duration=3.0, with_audio=True)


@pytest.fixture()
def long_video(tmp_video_dir: Path) -> Path:
    """35-second clip, exceeds the 30s cap."""
    return make_video(tmp_video_dir / "long.mp4", duration=35.0)


@pytest.fixture()
def corrupted_video(tmp_video_dir: Path) -> Path:
    """An .mp4 file whose contents are garbage."""
    path = tmp_video_dir / "corrupted.mp4"
    path.write_bytes(b"\x00\x01\x02\x03" * 512)
    return path


@pytest.fixture()
def unsupported_video(tmp_video_dir: Path) -> Path:
    """A real video with an unsupported extension."""
    real = make_video(tmp_video_dir / "real.mp4", duration=1.0)
    renamed = tmp_video_dir / "real.wmv"
    shutil.move(str(real), str(renamed))
    return renamed


@pytest.fixture()
def data_root(tmp_path: Path) -> Path:
    """Fresh per-test data root with the Phase 2 layout."""
    root = tmp_path / "data"
    for sub in ("input", "frames", "audio", "masks", "output"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root
