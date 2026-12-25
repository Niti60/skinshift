"""Video ingestion for GTA V gameplay footage.

Uses FFprobe for metadata extraction. Frames are never decoded here;
see app.processing.frame_extractor for extraction.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv"})

MAX_DURATION_SECONDS: float = 30.0

FFPROBE_TIMEOUT_SECONDS: float = 60.0


class VideoIngestionError(Exception):
    """Base error for video ingestion failures."""


class VideoNotFoundError(VideoIngestionError):
    """The input file does not exist or is not a readable file."""


class UnsupportedFormatError(VideoIngestionError):
    """The file extension is not one of the supported container formats."""


class VideoTooLongError(VideoIngestionError):
    """The video duration exceeds the configured maximum."""


class CorruptedVideoError(VideoIngestionError):
    """FFprobe could not parse the file, or it has no usable video stream."""


@dataclass(frozen=True)
class AudioInfo:
    """Audio stream metadata."""

    codec: str
    sample_rate: int
    channels: int
    duration_seconds: float | None


@dataclass(frozen=True)
class VideoInfo:
    """Metadata describing a gameplay video file."""

    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    codec: str
    audio: AudioInfo | None
    avg_fps: float | None = None
    tags: dict[str, str] = field(default_factory=dict)

    @property
    def is_variable_frame_rate(self) -> bool:
        """True when FPS metadata is not a reliable per-frame timestamp.

        FFprobe reports r_frame_rate (inferred constant rate) and
        avg_frame_rate (total frames / total duration). A meaningful gap
        between them indicates variable frame rate, which GTA V captures
        often have. Frame timestamps must come from packet data, not
        from a constant 1/fps grid.
        """
        if self.avg_fps is None or self.avg_fps <= 0 or self.fps <= 0:
            return True
        return abs(self.fps - self.avg_fps) / max(self.fps, self.avg_fps) > 0.02


def ffmpeg_binary() -> Path:
    """Return the FFmpeg executable path, raising if unavailable."""
    path = shutil.which("ffmpeg")
    if path is None:
        raise VideoIngestionError(
            "FFmpeg not found on PATH. Install it (see README) before processing video."
        )
    return Path(path)


def ffprobe_binary() -> Path:
    """Return the FFprobe executable path, raising if unavailable."""
    path = shutil.which("ffprobe")
    if path is None:
        raise VideoIngestionError(
            "FFprobe not found on PATH. Install it (see README) before processing video."
        )
    return Path(path)


def _run_ffprobe(args: list[str]) -> str:
    """Run FFprobe and return stdout, raising CorruptedVideoError on failure."""
    cmd = [str(ffprobe_binary()), *args]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=FFPROBE_TIMEOUT_SECONDS,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raise CorruptedVideoError(f"FFprobe timed out reading: {args[-1]}") from exc
    except OSError as exc:
        raise CorruptedVideoError(f"Failed to execute FFprobe: {exc}") from exc
    if result.returncode != 0:
        stderr = (result.stderr or "").strip().splitlines()
        detail = stderr[-1] if stderr else "unknown FFprobe error"
        raise CorruptedVideoError(f"FFprobe failed: {detail}")
    return result.stdout


def validate_video_path(path: Path) -> Path:
    """Return the resolved path if it points at a supported video file.

    Raises:
        VideoNotFoundError: If the path is not an existing readable file.
        UnsupportedFormatError: If the extension is not supported.
    """
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise VideoNotFoundError(f"Video file not found: {resolved}")
    if not resolved.is_file():
        raise VideoNotFoundError(f"Path is not a file: {resolved}")
    if not _is_readable(resolved):
        raise VideoNotFoundError(f"File is not readable: {resolved}")
    if resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFormatError(
            f"Unsupported video extension '{resolved.suffix}' for {resolved.name}. "
            f"Supported: {supported}"
        )
    return resolved


def _is_readable(path: Path) -> bool:
    """Check read permission without opening the file."""
    import os

    return os.access(path, os.R_OK)


def _rational_rate(value: str | None) -> float | None:
    """Parse an FFprobe rational string like '30000/1001' to a float."""
    if not value:
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            den_f = float(den)
            if den_f == 0:
                return None
            return float(num) / den_f
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


def _parse_audio_stream(stream: dict[str, object]) -> AudioInfo:
    """Build AudioInfo from an FFprobe audio stream object."""
    duration_raw = stream.get("duration")
    duration = float(duration_raw) if duration_raw not in (None, "N/A") else None
    sample_rate = stream.get("sample_rate")
    channels = stream.get("channels")
    return AudioInfo(
        codec=str(stream.get("codec_name", "unknown")),
        sample_rate=int(sample_rate) if sample_rate not in (None, "N/A") else 0,
        channels=int(channels) if channels not in (None, "N/A") else 0,
        duration_seconds=duration,
    )


def read_video_info(path: Path) -> VideoInfo:
    """Read metadata from a video file using FFprobe.

    Raises:
        VideoNotFoundError: If the file does not exist or is unreadable.
        UnsupportedFormatError: If the extension is not supported.
        VideoTooLongError: If the duration exceeds MAX_DURATION_SECONDS.
        CorruptedVideoError: If the file cannot be parsed or has no video.
    """
    resolved = validate_video_path(path)

    output = _run_ffprobe(
        [
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(resolved),
        ]
    )

    try:
        payload = json.loads(output)
    except json.JSONDecodeError as exc:
        raise CorruptedVideoError(f"FFprobe returned malformed JSON: {exc}") from exc

    streams = payload.get("streams") or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise CorruptedVideoError(f"No video stream found in {resolved.name}")
    video_stream = video_streams[0]

    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    audio = _parse_audio_stream(audio_streams[0]) if audio_streams else None

    fmt = payload.get("format") or {}
    duration_raw = fmt.get("duration") or video_stream.get("duration")
    try:
        duration = float(duration_raw) if duration_raw not in (None, "N/A") else 0.0
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise CorruptedVideoError(f"Could not determine duration of {resolved.name}")

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise CorruptedVideoError(
            f"Invalid video dimensions in {resolved.name}: {width}x{height}"
        )

    fps = _rational_rate(video_stream.get("r_frame_rate"))
    avg_fps = _rational_rate(video_stream.get("avg_frame_rate"))
    if not fps or fps <= 0:
        fps = avg_fps if avg_fps and avg_fps > 0 else 0.0
    if fps <= 0:
        raise CorruptedVideoError(f"Could not determine frame rate of {resolved.name}")

    nb_frames = video_stream.get("nb_frames")
    frame_count = int(nb_frames) if nb_frames not in (None, "N/A") else 0
    if frame_count <= 0:
        # Some containers omit nb_frames; estimate from duration and avg rate.
        if avg_fps and avg_fps > 0:
            frame_count = int(round(duration * avg_fps))
        else:
            frame_count = int(round(duration * fps))

    if duration > MAX_DURATION_SECONDS:
        raise VideoTooLongError(
            f"Video duration {duration:.2f}s exceeds the {MAX_DURATION_SECONDS:.0f}s "
            f"maximum: {resolved.name}"
        )

    tags = {str(k): str(v) for k, v in (fmt.get("tags") or {}).items()}

    return VideoInfo(
        path=resolved,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=duration,
        codec=str(video_stream.get("codec_name", "unknown")),
        audio=audio,
        avg_fps=avg_fps,
        tags=tags,
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m app.video.video_loader <video_path>")
        raise SystemExit(1)
    try:
        info = read_video_info(Path(sys.argv[1]))
    except VideoIngestionError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
    vfr = " (variable frame rate)" if info.is_variable_frame_rate else ""
    print(
        f"{info.path.name}: {info.width}x{info.height} @ {info.fps:.3f} fps, "
        f"{info.frame_count} frames, {info.duration_seconds:.3f}s, codec={info.codec}"
        f"{vfr}, audio={'yes' if info.audio else 'no'}"
    )
