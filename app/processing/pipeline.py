"""End-to-end ingestion pipeline: frames + audio into a processing directory.

Each video gets its own directory under data/frames/<video_id>/ holding
frames and manifest.json, and data/audio/<video_id>/ holding
original_audio.wav when audio is present and requested.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.audio.audio_extractor import (
    AudioExtractionError,
    AudioExtractionResult,
    NoAudioStreamError,
    extract_audio,
)
from app.processing.frame_extractor import (
    ExtractionResult,
    extract_frames,
)
from app.video.video_loader import VideoIngestionError, VideoInfo, read_video_info


def video_id(path: Path) -> str:
    """Stable per-video directory name: sanitized stem + short content hash."""
    import hashlib

    resolved = path.expanduser().resolve()
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in resolved.stem)
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}"


@dataclass(frozen=True)
class PipelineResult:
    """Everything produced by processing one video."""

    info: VideoInfo
    frames: ExtractionResult
    audio: AudioExtractionResult | None
    audio_skipped: bool
    processing_dir: Path


def process_video(
    input_path: Path,
    data_root: Path,
    interval: int = 1,
    max_frames: int | None = None,
    extract_audio_track: bool = False,
) -> PipelineResult:
    """Run frame (and optionally audio) extraction for one video.

    Args:
        input_path: Source video under data/input (or anywhere readable).
        data_root: Project data directory (contains frames/, audio/).
        interval: Keep every Nth frame.
        max_frames: Maximum frames to write.
        extract_audio_track: When True, extract original audio to
            data/audio/<video_id>/original_audio.wav when present.

    Raises:
        VideoIngestionError subclasses: On invalid input or processing failure.
    """
    info = read_video_info(input_path)
    vid = video_id(info.path)

    frames_dir = data_root / "frames" / vid
    audio_dir = data_root / "audio" / vid

    frames = extract_frames(
        info.path,
        frames_dir,
        interval=interval,
        max_frames=max_frames,
    )

    audio_result: AudioExtractionResult | None = None
    audio_skipped = False
    if extract_audio_track:
        try:
            audio_result = extract_audio(info.path, audio_dir / "original_audio.wav")
        except NoAudioStreamError:
            audio_skipped = True

    return PipelineResult(
        info=info,
        frames=frames,
        audio=audio_result,
        audio_skipped=audio_skipped,
        processing_dir=frames_dir,
    )
