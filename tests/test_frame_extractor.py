"""Tests for app.processing.frame_extractor (Phase 2 extraction)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.processing.frame_extractor import (
    ExtractionError,
    extract_frames,
    frame_filename,
    load_manifest,
    output_frame_path,
    parse_pts_times,
)
from app.video.video_loader import VideoTooLongError


def test_extract_frames_basic(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "frames"
    result = extract_frames(sample_video, out)
    assert result.frames_written > 0
    assert result.interval == 1
    assert result.truncated is False
    assert result.manifest_path.is_file()
    assert (out / "manifest.json").is_file()
    assert result.frames_written == len(list(out.glob("frame_*.png")))


def test_extract_frames_filenames_sequential(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "frames"
    result = extract_frames(sample_video, out)
    names = sorted(p.name for p in out.glob("frame_*.png"))
    expected = [frame_filename(i) for i in range(1, result.frames_written + 1)]
    assert names == expected


def test_extract_frames_interval(sample_video: Path, tmp_path: Path) -> None:
    out_all = tmp_path / "all"
    out_half = tmp_path / "half"
    r_all = extract_frames(sample_video, out_all)
    r_half = extract_frames(sample_video, out_half, interval=2)
    assert r_half.frames_written == r_all.frames_written // 2 + r_all.frames_written % 2


def test_extract_frames_max_frames(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "frames"
    result = extract_frames(sample_video, out, max_frames=5)
    assert result.frames_written == 5
    assert result.truncated is True
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["truncated"] is True
    assert manifest["frame_count"] == 5


def test_manifest_timestamps_monotonic(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "frames"
    result = extract_frames(sample_video, out)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    times = [f["timestamp_seconds"] for f in manifest["frames"]]
    assert times == sorted(times)
    assert all(t >= 0 for t in times)


def test_manifest_timestamps_align_with_fps(sample_video: Path, tmp_path: Path) -> None:
    """For a constant-rate source, timestamps should sit on the 1/fps grid."""
    out = tmp_path / "frames"
    result = extract_frames(sample_video, out, interval=2)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    step = 2 / 10.0
    for f in manifest["frames"]:
        expected = (f["index"] - 1) * step
        assert f["timestamp_seconds"] == pytest.approx(expected, abs=0.05)


def test_manifest_frame_records(sample_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "frames"
    result = extract_frames(sample_video, out)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["video_codec"] == "mpeg4"
    assert manifest["video_width"] == 64
    assert manifest["video_height"] == 48
    for entry in manifest["frames"]:
        assert entry["width"] == 64
        assert entry["height"] == 48
        assert (out / entry["filename"]).is_file()


def test_manifest_frame_dimensions_match_video(sample_video: Path, tmp_path: Path) -> None:
    import cv2

    out = tmp_path / "frames"
    result = extract_frames(sample_video, out, max_frames=2)
    first = cv2.imread(str(output_frame_path(out, 1)))
    assert first is not None
    height, width = first.shape[:2]
    assert (width, height) == (64, 48)


def test_extract_rejects_too_long_video(long_video: Path, tmp_path: Path) -> None:
    with pytest.raises(VideoTooLongError):
        extract_frames(long_video, tmp_path / "frames")


def test_extract_rejects_corrupted(corrupted_video: Path, tmp_path: Path) -> None:
    from app.video.video_loader import CorruptedVideoError

    with pytest.raises((CorruptedVideoError, ExtractionError)):
        extract_frames(corrupted_video, tmp_path / "frames")


def test_extract_rejects_missing_file(tmp_path: Path) -> None:
    from app.video.video_loader import VideoNotFoundError

    with pytest.raises(VideoNotFoundError):
        extract_frames(tmp_path / "missing.mp4", tmp_path / "frames")


def test_extract_invalid_interval(sample_video: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="interval"):
        extract_frames(sample_video, tmp_path / "frames", interval=0)


def test_extract_invalid_max_frames(sample_video: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_frames"):
        extract_frames(sample_video, tmp_path / "frames", max_frames=0)


def test_parse_pts_times() -> None:
    log = (
        "[Parsed_showinfo_0 @ 000] n:   0 pts:      0 pts_time:0       "
        "duration:      1 duration_time:0.1\n"
        "[Parsed_showinfo_0 @ 000] n:   1 pts:   1001 pts_time:0.1001  "
        "duration:      1 duration_time:0.1\n"
        "frame= 2 fps=0.0 q=-0.0 Lsize=       1kB time=00:00:00.20\n"
        "[Parsed_showinfo_0 @ 000] n:   2 pts:   2002 pts_time:0.2002\n"
    )
    times = parse_pts_times(log)
    assert times == [0.0, 0.1001, 0.2002]


def test_parse_pts_times_empty() -> None:
    assert parse_pts_times("no relevant output here") == []


def test_load_manifest_missing(tmp_path: Path) -> None:
    with pytest.raises(ExtractionError):
        load_manifest(tmp_path / "manifest.json")


def test_load_manifest_malformed(tmp_path: Path) -> None:
    bad = tmp_path / "manifest.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ExtractionError):
        load_manifest(bad)


def test_no_silent_frame_drop(sample_video: Path, tmp_path: Path) -> None:
    """Every expected frame file must exist; count matches manifest."""
    out = tmp_path / "frames"
    result = extract_frames(sample_video, out)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    written = sorted(p.name for p in out.glob("frame_*.png"))
    declared = sorted(f["filename"] for f in manifest["frames"])
    assert written == declared
    assert result.frames_written == len(declared)
