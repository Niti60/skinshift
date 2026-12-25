"""Frame extraction from gameplay videos using FFmpeg.

Frames are extracted with their original packet timestamps (pts_time)
preserved, so variable frame rate sources keep true timing. A JSON
manifest records index, timestamp, dimensions and filename per frame.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from app.video.video_loader import (
    CorruptedVideoError,
    VideoIngestionError,
    VideoInfo,
    VideoTooLongError,
    ffmpeg_binary,
    read_video_info,
)

FFMPEG_TIMEOUT_SECONDS: float = 600.0


class ExtractionError(VideoIngestionError):
    """Frame extraction failed."""


@dataclass(frozen=True)
class FrameRecord:
    """One frame's entry in the extraction manifest."""

    index: int
    timestamp_seconds: float
    width: int
    height: int
    filename: str


@dataclass(frozen=True)
class ExtractionResult:
    """Summary of an extraction run."""

    video_path: Path
    output_dir: Path
    manifest_path: Path
    frames_written: int
    interval: int
    max_frames: int | None
    truncated: bool


def frame_filename(index: int) -> str:
    """Build the zero-padded filename for a frame index (1-based)."""
    return f"frame_{index:06d}.png"


def output_frame_path(output_dir: Path, index: int) -> Path:
    """Build the full path for an extracted frame."""
    return output_dir / frame_filename(index)


def build_manifest(records: list[FrameRecord], info: VideoInfo) -> dict[str, object]:
    """Build the manifest dict written alongside extracted frames."""
    return {
        "video": str(info.path),
        "video_codec": info.codec,
        "video_width": info.width,
        "video_height": info.height,
        "video_fps": info.fps,
        "video_avg_fps": info.avg_fps,
        "variable_frame_rate": info.is_variable_frame_rate,
        "video_duration_seconds": info.duration_seconds,
        "video_frame_count": info.frame_count,
        "interval": 1,
        "frame_count": len(records),
        "frames": [
            {
                "index": r.index,
                "timestamp_seconds": r.timestamp_seconds,
                "width": r.width,
                "height": r.height,
                "filename": r.filename,
            }
            for r in records
        ],
    }


def parse_pts_times(stderr: str) -> list[float]:
    """Extract per-frame pts_time values from FFmpeg's stderr log.

    The showinfo filter emits lines like:
      [Parsed_showinfo_0 @ ...] n:   0 pts:      0 pts_time:0 pos: ...
    """
    times: list[float] = []
    for line in stderr.splitlines():
        if "pts_time:" not in line or "Parsed_showinfo" not in line:
            continue
        after = line.split("pts_time:", 1)[1].strip()
        token = after.split(" ")[0]
        try:
            times.append(float(token))
        except ValueError:
            continue
    return times


def extract_frames(
    video_path: Path,
    output_dir: Path,
    interval: int = 1,
    max_frames: int | None = None,
) -> ExtractionResult:
    """Extract frames from ``video_path`` into ``output_dir``.

    Args:
        video_path: Source video, validated via app.video.video_loader.
        output_dir: Directory receiving frame_XXXXXX.png + manifest.json.
        interval: Keep every Nth source frame (1 = all frames).
        max_frames: Hard cap on frames written; None = no cap.

    Raises:
        VideoNotFoundError / UnsupportedFormatError / VideoTooLongError /
        CorruptedVideoError: From video validation.
        ValueError: If interval < 1 or max_frames < 1.
        ExtractionError: If FFmpeg fails or no frames are produced.
    """
    if interval < 1:
        raise ValueError(f"interval must be >= 1, got {interval}")
    if max_frames is not None and max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")

    from tqdm import tqdm

    info = read_video_info(video_path)  # validates + enforces duration cap
    output_dir.mkdir(parents=True, exist_ok=True)

    # showinfo prints each output frame's pts_time to stderr. The select
    # filter keeps every Nth frame without decoding differently.
    cmd = [
        str(ffmpeg_binary()),
        "-nostdin",
        "-i",
        str(info.path),
        "-vf",
        f"showinfo,select='not(mod(n\\,{interval}))'",
        "-fps_mode",
        "passthrough",
        "-start_number",
        "1",
        str(output_dir / "frame_%06d.png"),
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
        raise ExtractionError(f"FFmpeg timed out extracting {info.path}") from exc
    except OSError as exc:
        raise ExtractionError(f"Failed to execute FFmpeg: {exc}") from exc

    if result.returncode != 0:
        stderr_tail = (result.stderr or "").strip().splitlines()
        detail = stderr_tail[-1] if stderr_tail else "unknown FFmpeg error"
        raise ExtractionError(f"FFmpeg extraction failed: {detail}")

    pts_times = parse_pts_times(result.stderr or "")
    if not pts_times:
        raise ExtractionError(
            f"No frame timestamps parsed from FFmpeg output for {info.path.name}"
        )

    total_source_frames = len(pts_times)
    selected_times = pts_times[::interval]

    if max_frames is not None and len(selected_times) > max_frames:
        selected_times = selected_times[:max_frames]
        truncated = True
    else:
        truncated = False

    records: list[FrameRecord] = []
    progress = tqdm(
        total=len(selected_times),
        desc="Extracting frames",
        unit="frame",
        leave=True,
    )
    try:
        for i, ts in enumerate(selected_times, start=1):
            path = output_frame_path(output_dir, i)
            if not path.is_file():
                raise ExtractionError(f"FFmpeg did not write expected frame: {path}")
            records.append(
                FrameRecord(
                    index=i,
                    timestamp_seconds=ts,
                    width=info.width,
                    height=info.height,
                    filename=path.name,
                )
            )
            progress.update(1)
    finally:
        progress.close()

    if not records:
        raise ExtractionError(f"No frames extracted from {info.path}")

    manifest = build_manifest(records, info)
    manifest["interval"] = interval
    if max_frames is not None:
        manifest["max_frames"] = max_frames
    manifest["source_frames_decoded"] = total_source_frames
    manifest["truncated"] = truncated

    manifest_path = output_dir / "manifest.json"
    try:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    except OSError as exc:
        raise ExtractionError(f"Failed to write manifest: {exc}") from exc

    return ExtractionResult(
        video_path=info.path,
        output_dir=output_dir,
        manifest_path=manifest_path,
        frames_written=len(records),
        interval=interval,
        max_frames=max_frames,
        truncated=truncated,
    )


def load_manifest(manifest_path: Path) -> dict[str, object]:
    """Read a manifest.json written by extract_frames.

    Raises:
        ExtractionError: If the manifest is missing or malformed.
    """
    if not manifest_path.is_file():
        raise ExtractionError(f"Manifest not found: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractionError(f"Failed to read manifest {manifest_path}: {exc}") from exc
    if not isinstance(payload, dict) or "frames" not in payload:
        raise ExtractionError(f"Malformed manifest: {manifest_path}")
    return payload
