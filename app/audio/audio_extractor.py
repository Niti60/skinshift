"""Audio extraction from gameplay videos using FFmpeg.

Extracts the original audio track to a separate WAV file without
touching the source video. Videos without audio streams are handled
gracefully (an explicit NoAudioStreamError, not a crash).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from app.video.video_loader import (
    AudioInfo,
    VideoIngestionError,
    VideoInfo,
    ffmpeg_binary,
    read_video_info,
)

FFMPEG_TIMEOUT_SECONDS: float = 300.0

# 48 kHz stereo 16-bit PCM: standard for gameplay capture, lossless.
DEFAULT_SAMPLE_RATE = 48000


class AudioExtractionError(VideoIngestionError):
    """Audio extraction failed."""


class NoAudioStreamError(VideoIngestionError):
    """The source video contains no audio stream."""


@dataclass(frozen=True)
class AudioExtractionResult:
    """Summary of an audio extraction run."""

    video_path: Path
    output_path: Path
    duration_seconds: float
    sample_rate: int
    channels: int
    codec: str


def extract_audio(
    video_path: Path,
    output_path: Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> AudioExtractionResult:
    """Extract the first audio stream of ``video_path`` to a WAV file.

    The source video is never modified. The WAV preserves original
    timing via FFmpeg's stream copy of decoded samples into PCM.

    Raises:
        VideoNotFoundError / UnsupportedFormatError / VideoTooLongError /
        CorruptedVideoError: From video validation.
        NoAudioStreamError: If the video has no audio stream.
        AudioExtractionError: If FFmpeg fails or output is invalid.
    """
    info = read_video_info(video_path)
    if info.audio is None:
        raise NoAudioStreamError(f"Video has no audio stream: {info.path.name}")

    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(ffmpeg_binary()),
        "-nostdin",
        "-i",
        str(info.path),
        "-map",
        "0:a:0",
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        str(output_path),
        "-y",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioExtractionError(f"FFmpeg timed out extracting audio from {info.path}") from exc
    except OSError as exc:
        raise AudioExtractionError(f"Failed to execute FFmpeg: {exc}") from exc

    if result.returncode != 0:
        stderr_tail = (result.stderr or "").strip().splitlines()
        detail = stderr_tail[-1] if stderr_tail else "unknown FFmpeg error"
        raise AudioExtractionError(f"FFmpeg audio extraction failed: {detail}")

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise AudioExtractionError(f"FFmpeg produced no audio output: {output_path}")

    audio_info: AudioInfo = info.audio
    return AudioExtractionResult(
        video_path=info.path,
        output_path=output_path,
        duration_seconds=audio_info.duration_seconds
        if audio_info.duration_seconds is not None
        else info.duration_seconds,
        sample_rate=audio_info.sample_rate or sample_rate,
        channels=audio_info.channels,
        codec=audio_info.codec,
    )


def has_audio_stream(path: Path) -> bool:
    """Return True if the video contains at least one audio stream."""
    return read_video_info(path).audio is not None
