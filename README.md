# Skinshift

An experimental AI-powered gaming video transformation project. The long-term
goal is to let gamers change their in-game character's outfit in gameplay
clips using AI while preserving character identity, movement, the original
environment, timing, and audio.

**GTA V is the initial target game.**

## What Skinshift Is

Skinshift takes a short gameplay clip and a description of the outfit you
want, then rewrites the player character's clothing frame by frame while
leaving everything else — the world, the motion, the sound — untouched.

## The Problem It Aims To Solve

Existing video-editing workflows make character outfit changes a manual,
frame-by-frame rotoscoping task. Generative video models can hallucinate a
new look but rarely preserve a specific character's identity, movement, or
the surrounding scene across hundreds of frames. Skinshift aims to solve
this by combining classical computer vision (detection, segmentation,
tracking) with generative models applied only to the character region — so
the rest of the frame, and the original audio, stay pixel-identical.

## Intended Workflow (End Goal)

1. **Ingest** a gameplay clip (MP4/MOV/MKV, up to 30 seconds).
2. **Extract** frames with their true timestamps (variable frame rate aware).
3. **Detect** the player character in a reference frame.
4. **Segment** the character at pixel level.
5. **Track** the character across frames, propagating masks with optical flow.
6. **Generate** the new outfit inside the tracked mask region only.
7. **Reconstruct** the video with the original audio and timing intact.

## Current Development Status

| Phase | Status |
|---|---|
| 1. Project setup, environment verification | ✅ Complete |
| 2. Video ingestion, frame extraction, audio extraction | ✅ Complete |
| 3. Character detection and segmentation (U2-Net) | ✅ Complete |
| 4. Optical-flow tracking and mask propagation | ✅ Complete |
| 5. Outfit generation (AI) | ❌ Not started |
| 6. Video reconstruction with original audio | ❌ Not started |

**Outfit transformation is not implemented yet.** The project currently
provides the preprocessing pipeline: given a gameplay clip, it produces
per-frame character masks and tracking metadata that a future generative
stage would use.

**Real GTA V footage validation is still pending.** All automated tests use
synthetic videos. The pipeline has not been evaluated on actual gameplay.

**Not production-ready.** This is an experimental project under active
development.

## Technical Architecture

```
gameplay.mp4
    │
    ▼
┌─────────────────────┐
│ app/video/          │  FFprobe metadata, duration cap (30s), VFR detection
│  video_loader.py    │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│ app/processing/     │  FFmpeg frame extraction + per-frame manifest
│  frame_extractor.py │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│ app/audio/          │  Original audio → WAV (timing preserved)
│  audio_extractor.py │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│ app/detection/      │  Player character box (auto via U2-Net, or user JSON box)
│  character_detector │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│ app/segmentation/   │  Pixel masks + overlays + mask manifest
│  character_segmenter│
│  mask_store         │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│ app/tracking/       │  Mask propagation via LK optical flow,
│  mask_tracker       │  drift detection, re-anchoring, temporal smoothing
└─────────┬───────────┘
          ▼
   (future) outfit generation → reconstruction
```

Each stage is an independent package; frames and masks are exchanged as
files with JSON manifests, so any stage can be re-run or replaced.

## Technology Stack

- **Python 3.11**
- **OpenCV** — video I/O, optical flow, image processing
- **FFmpeg / FFprobe** — decoding, frame extraction, audio extraction
- **rembg + ONNX Runtime** — U2-Net human segmentation (CPU, no PyTorch)
- **NumPy, Pillow, tqdm, python-dotenv** — utilities
- **pytest** — testing

All dependencies are free and open-source. No paid APIs. No model training.

## Hardware Requirements and CPU-Only Limitations

Developed and tested on:

| Component | Detail |
|---|---|
| CPU | Intel i5-8500T (6 cores) |
| RAM | 16 GB |
| GPU | Intel UHD 630 — **no CUDA, no NVIDIA** |

Everything runs on CPU. Practical consequences:

- U2-Net segmentation: ~0.6 s per frame.
- Optical-flow tracking: ~0.14 s per frame (after the initial anchor).
- A 30-second 60 fps clip is ~1800 frames → roughly 4 minutes to track,
  or ~18 minutes to segment every frame from scratch.
- Memory usage is bounded (~4 MB peak for tracking); videos are streamed,
  never loaded fully into RAM.

There are no GPU-specific code paths, and no performance guarantees are
made for other hardware.

## Installation (Windows)

### 1. Prerequisites

- **Python 3.11** (`py -3.11` available)
- **Git**
- **FFmpeg** (free, see below)

### 2. FFmpeg

Install via winget:

```powershell
winget install --id Gyan.FFmpeg -e
```

This adds FFmpeg to the user PATH in the registry. **Open a new PowerShell
window**, then verify both commands:

```powershell
ffmpeg -version
ffprobe -version
```

If a new shell still cannot find `ffmpeg`, sign out and back in so the
updated PATH propagates.

Manual alternative: download a build from
[gyan.dev](https://www.gyan.dev/ffmpeg/builds/) or
[BtbN's releases](https://github.com/BtbN/FFmpeg-Builds/releases), extract
to `C:\ffmpeg`, and add `C:\ffmpeg\bin` to your user PATH.

### 3. Clone and set up the virtual environment

```powershell
git clone https://github.com/Niti60/skinshift.git
cd skinshift
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, allow it for the current session
only:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

The prompt shows `(.venv)` when activated.

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This installs OpenCV, NumPy, Pillow, tqdm, python-dotenv, pytest, rembg,
and ONNX Runtime (~200 MB of wheels). The U2-Net model (~176 MB) is
downloaded automatically to `~\.rembg\` on first use and is not stored in
the repository.

### 5. Verify the environment

```powershell
python scripts\verify_environment.py
```

All checks should show `[PASS]`.

## Usage

All commands run from the project root with the virtual environment active.

### 1. Extract frames and audio from a gameplay clip

```powershell
python scripts\process_video.py --input data\input\gameplay.mp4 --extract-audio
```

Output: per-video directory under `data\frames\<video_id>\` containing
`frame_XXXXXX.png` files and a `manifest.json` (frame index, timestamp,
dimensions), plus `data\audio\<video_id>\original_audio.wav` when audio is
present.

Optional flags: `--interval N` (keep every Nth frame), `--max-frames N`.

### 2. Detect and segment the character (per-frame segmentation)

```powershell
python scripts\segment_character.py --frames-dir data\frames\<video_id>
```

Output: `data\masks\<video_id>\` with `mask_XXXXXX.png`,
`overlay_XXXXXX.png` (green-tinted inspection images), and
`mask_manifest.json`.

If automatic detection fails (or the character is partially off-screen),
pass a user box instead:

```powershell
python scripts\segment_character.py --frames-dir data\frames\<video_id> --user-box box.json
```

`box.json`:

```json
{"x": 130, "y": 80, "width": 60, "height": 140}
```

### 3. Track the character with mask propagation (faster)

```powershell
python scripts\track_character.py --frames-dir data\frames\<video_id>
```

Segments once, then propagates the mask with optical flow, re-anchoring
automatically when tracking confidence drops. Roughly 4× faster than
per-frame segmentation. Supports the same `--user-box`, `--dilate`, and
`--no-overlay` flags as `segment_character.py`.

## Tests

```powershell
python -m pytest tests\ -v
```

The suite uses synthetic videos generated with FFmpeg at test time — no
GTA V footage or model downloads required. Two model-dependent tests are
skipped automatically when the U2-Net model is not cached locally.

## Project Structure

```
skinshift/
├── app/
│   ├── video/            # Video loading (FFprobe)
│   ├── processing/       # Frame extraction, pipeline orchestration
│   ├── audio/            # Audio extraction
│   ├── detection/        # Character detection
│   ├── segmentation/     # Character segmentation, mask storage
│   ├── tracking/         # Optical-flow mask propagation
│   ├── generation/       # Reserved: outfit generation (not implemented)
│   └── utils/            # Shared helpers
├── tests/                # Synthetic-video test suite
├── data/
│   ├── input/            # Source clips (gitignored)
│   ├── frames/           # Extracted frames + manifests (gitignored)
│   ├── audio/            # Extracted audio (gitignored)
│   ├── masks/            # Masks, overlays, manifests (gitignored)
│   └── output/           # Final videos (gitignored)
├── models/               # Model weights (gitignored, empty)
├── scripts/
│   ├── verify_environment.py
│   ├── process_video.py
│   ├── segment_character.py
│   └── track_character.py
├── requirements.txt
└── README.md
```

## Current Limitations

- **No outfit generation.** The pipeline stops at tracking; nothing changes
  the character's appearance yet.
- **No real-footage validation.** Tested only on synthetic clips.
- **CPU speed.** ~0.6 s/frame segmentation, ~0.14 s/frame tracking on the
  reference hardware. No GPU acceleration.
- **30-second limit** on input clips, enforced at ingestion.
- **Segmentation model is photo-trained** (U2-Net on real humans); stylized
  game characters may segment imperfectly. A user-provided box is the
  fallback.
- **Occlusions longer than 5 frames** hold the last mask rather than
  predicting through them.
- **Windows-first.** Developed on Windows 11; other platforms are untested.

## Roadmap

1. **Real-footage validation** — run the pipeline on actual GTA V gameplay
   and tune thresholds.
2. **Tracking improvements** — motion prediction through occlusions,
   scale-aware propagation, sub-pixel mask refinement.
3. **Outfit generation** — a masked inpainting/diffusion stage that edits
   only the character region, conditioned on a user outfit prompt.
4. **Temporal consistency** — enforce outfit stability across frames.
5. **Reconstruction** — reassemble frames into video with the original
   audio and timing.

## Contributing

This is a personal experimental project, but feedback and suggestions are
welcome:

- **Issues**: report bugs or suggest features via GitHub Issues.
- **Pull requests**: open one per change, with tests. Run
  `python -m pytest tests\` before submitting.
- **Code style**: type hints on public functions, `pathlib` paths, module
  docstrings, no hardcoded absolute paths.

## License

Not yet licensed. All rights reserved until a license is chosen.
