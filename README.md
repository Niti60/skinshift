# Skinshift

AI-powered gaming video character outfit transformation, targeting GTA V
gameplay footage first. Given a gameplay clip, the pipeline replaces the
player character's outfit while preserving temporal consistency, original
audio, and timing.

## Project Overview

Skinshift is a modular, zero-budget pipeline built from free and
open-source tools. It runs entirely on CPU hardware with no NVIDIA GPU
required.

## Pipeline Architecture

1. **Video ingestion** (`app/video/`) - load gameplay footage and metadata.
2. **Frame extraction** (`app/processing/`) - decode frames for processing.
3. **Detection** (`app/detection/`) - locate the player character.
4. **Segmentation** (`app/segmentation/`) - isolate the character per frame.
5. **Tracking** (`app/tracking/`) - follow the character across frames.
6. **Generation** (`app/generation/`) - AI outfit transformation.
7. **Reconstruction** - reassemble frames into video with original audio.

Only ingestion and frame extraction are scaffolded in Phase 1. Detection,
segmentation, tracking, and generation are reserved for later phases.

## Hardware Constraints

| Component | Detail |
|---|---|
| CPU | Intel i5-8500T |
| RAM | 16 GB |
| GPU | Intel UHD 630 (no CUDA) |
| Budget | Zero - free/open-source tools only |

No CUDA-dependent code paths. Model choices must fit in RAM and run on CPU
within practical time budgets.

## Project Structure

```
skinshift/
├── app/
│   ├── video/            # Video loading (video_loader.py)
│   ├── processing/       # Frame extraction (frame_extractor.py)
│   ├── detection/        # Reserved: character detection
│   ├── segmentation/     # Reserved: character segmentation
│   ├── tracking/         # Reserved: character tracking
│   ├── generation/       # Reserved: AI outfit generation
│   └── utils/            # Shared helpers
├── tests/                # Unit tests
├── data/
│   ├── input/            # Source gameplay videos (gitignored)
│   ├── frames/           # Extracted frames (gitignored)
│   ├── masks/            # Segmentation masks (gitignored)
│   └── output/           # Final videos (gitignored)
├── models/               # Model weights (gitignored)
├── scripts/              # Utility scripts
├── requirements.txt
└── README.md
```

## Setup Instructions (Windows PowerShell)

Open PowerShell in the project root (`C:\Users\nitis\OneDrive\Desktop\skinshift`).

### 1. Create the virtual environment

Use Python 3.11:

```powershell
py -3.11 -m venv .venv
```

### 2. Activate the virtual environment

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, allow the current session only:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

The prompt will show `(.venv)` when activated.

### 3. Install dependencies

With the virtual environment activated:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Or without activating (direct interpreter path):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Install FFmpeg (free, required for video/audio work)

FFmpeg 9.1 is installed on this machine via winget (Gyan.FFmpeg full build).
It was installed with:

```powershell
winget install --id Gyan.FFmpeg -e
```

This adds the FFmpeg `bin` directory to the **user** PATH in the registry.
Open a **new** PowerShell window so it picks up the updated PATH, then
verify both commands:

```powershell
ffmpeg -version
ffprobe -version
```

Expected output: `ffmpeg version 9.1-full_build-www.gyan.dev` and the
matching `ffprobe version 9.1-full_build-www.gyan.dev`.

If a newly opened shell still cannot find `ffmpeg`, sign out and back in
(or reboot) so the updated user PATH propagates to new processes.

**Manual alternative (if winget is unavailable):**

1. Download a build from https://www.gyan.dev/ffmpeg/builds/ or https://github.com/BtbN/FFmpeg-Builds/releases
2. Extract to `C:\ffmpeg`
3. Add `C:\ffmpeg\bin` to your user PATH environment variable
4. Open a new PowerShell window and verify as above

### 5. Run environment verification

From the project root with the virtual environment active:

```powershell
python scripts\verify_environment.py
```

Or directly:

```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py
```

Expected output: all PASS lines for Python/OpenCV/NumPy/Pillow/tqdm/
python-dotenv/pytest/memory, plus INFO lines for FFmpeg and GPU status.

## Development Rules

- Modular code; each pipeline stage is its own package.
- Type hints on all public functions.
- `pathlib.Path` everywhere; no hardcoded absolute paths.
- Basic error handling with clear exception messages.
- No heavyweight AI dependencies (PyTorch, SAM 2, Grounding DINO, FLUX,
  Diffusers) until a phase needs them.
- Model weights, generated videos, frames, and temp files stay out of Git.
- No paid APIs, no global Python installs, no system environment changes.
