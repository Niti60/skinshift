"""Environment verification for Skinshift Phase 1.

Checks Python, OpenCV, NumPy, Pillow, FFmpeg, system memory and GPU
information. Makes no assumption about CUDA or NVIDIA hardware.

Run from inside the project root with:
    .venv\\Scripts\\python.exe scripts\\verify_environment.py
"""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"


def check_python() -> None:
    version = platform.python_version()
    implementation = platform.python_implementation()
    status = PASS if sys.version_info[:2] == (3, 11) else WARN
    print(f"[{status}] Python: {implementation} {version}")
    print(f"       interpreter: {sys.executable}")


def package_version(module: object, distribution: str) -> str:
    """Resolve a package version: attribute first, then installed metadata."""
    version = getattr(module, "__version__", None)
    if version is None:
        from importlib.metadata import PackageNotFoundError, version as metadata_version

        try:
            return metadata_version(distribution)
        except PackageNotFoundError:
            return "unknown"
    return str(version)


def check_package(module_name: str, display_name: str, distribution: str | None = None) -> None:
    try:
        module = __import__(module_name)
    except ImportError as exc:
        print(f"[FAIL] {display_name}: import failed ({exc})")
        return
    print(f"[PASS] {display_name}: {package_version(module, distribution or module_name)}")


def _registry_path_dirs() -> list[Path]:
    """Return PATH directories from the registry (what new shells will see).

    The current process may have a stale PATH if FFmpeg was installed after
    this shell started. The registry is the source of truth for new shells.
    """
    import winreg

    dirs: list[str] = []
    for hive, subkey in (
        (winreg.HKEY_CURRENT_USER, r"Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
    ):
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _ = winreg.QueryValueEx(key, "Path")
            dirs.extend(p for p in value.split(";") if p.strip())
        except OSError:
            continue
    return dirs


def check_ffmpeg() -> None:
    path = shutil.which("ffmpeg")
    if path is not None:
        print(f"[PASS] FFmpeg: {path}")
        return

    # Fallback: search registry PATH dirs for ffmpeg.exe.
    for directory in _registry_path_dirs():
        candidate = Path(directory) / "ffmpeg.exe"
        if candidate.is_file():
            print(
                f"[PASS] FFmpeg: {candidate} "
                "(on registry PATH; restart this shell to pick it up)"
            )
            return

    print(
        "[WARN] FFmpeg: not found on PATH or registry PATH. Install it "
        "(see README) before video decoding or audio work."
    )


def check_memory() -> None:
    total_bytes: int | None = None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        statex = MEMORYSTATUSEX()
        statex.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(statex)):
            total_bytes = int(statex.ullTotalPhys)
            print(f"[PASS] System memory: {total_bytes / (1024 ** 3):.1f} GB total")
    except Exception:
        pass
    if total_bytes is None:
        print("[WARN] System memory: could not query (non-Windows platform?)")


def check_gpu() -> None:
    # No assumption of CUDA/NVIDIA: probe what is actually available.
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        print(f"[PASS] GPU: NVIDIA driver detected ({nvidia_smi})")
    else:
        print("[INFO] GPU: no NVIDIA driver (nvidia-smi not found)")

    try:
        import cv2

        build = cv2.getBuildInformation()
        cuda_line = next(
            (line.strip() for line in build.splitlines() if "CUDA" in line and ":" in line),
            None,
        )
        if cuda_line and cuda_line.lower().endswith("yes"):
            print(f"[INFO] OpenCV CUDA support: {cuda_line}")
        else:
            print("[INFO] OpenCV: built without CUDA (CPU-only, expected on this hardware)")
    except ImportError:
        pass

    try:
        import torch  # type: ignore[import-not-found]

        print(f"[INFO] PyTorch installed: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    except ImportError:
        print("[INFO] PyTorch: not installed (intentional in Phase 1)")


def main() -> int:
    print("=" * 60)
    print("Skinshift Phase 1 - Environment Verification")
    print("=" * 60)
    check_python()
    check_package("cv2", "OpenCV")
    check_package("numpy", "NumPy")
    check_package("PIL", "Pillow", "pillow")
    check_package("tqdm", "tqdm")
    check_package("dotenv", "python-dotenv", "python-dotenv")
    check_package("pytest", "pytest")
    check_ffmpeg()
    check_memory()
    check_gpu()
    print("=" * 60)
    print("Verification complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
