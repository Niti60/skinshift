"""Player character detection for GTA V gameplay frames.

Two-stage strategy:
1. Automatic: a human-segmentation model (u2net_human_seg via rembg)
   proposes a person mask; the largest connected component's bounding
   box becomes the character box.
2. Fallback: a user-provided bounding box, used when automatic
   detection fails or is low-confidence. GTA V's player character is
   usually the largest humanoid on screen, but the model is trained on
   real photos, so a manual box is a first-class path, not an error.

No training, no paid APIs. The heavy model import happens lazily so
the rest of the pipeline works without rembg installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Minimum fraction of frame area for a detected blob to count as the
# character (filters noise and tiny background people).
MIN_AREA_FRACTION: float = 0.005

# Minimum mask/box confidence: detected blob must cover at least this
# fraction of its bounding box, else the box is loose and unreliable.
MIN_BOX_FILL: float = 0.15


class DetectionError(Exception):
    """Character detection failed."""


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned pixel box: x, y = top-left corner."""

    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height

    def clipped(self, width: int, height: int) -> BoundingBox:
        """Return the box clamped to a width x height frame."""
        x0 = max(0, self.x)
        y0 = max(0, self.y)
        x1 = min(width, self.x + self.width)
        y1 = min(height, self.y + self.height)
        if x1 <= x0 or y1 <= y0:
            raise DetectionError(
                f"Box {self} is outside the {width}x{height} frame"
            )
        return BoundingBox(x=x0, y=y0, width=x1 - x0, height=y1 - y0)

    def scaled(self, fx: float, fy: float, width: int, height: int) -> BoundingBox:
        """Grow/shrink the box around its center, then clamp to the frame."""
        cx = self.x + self.width / 2
        cy = self.y + self.height / 2
        new_w = self.width * fx
        new_h = self.height * fy
        return BoundingBox(
            x=int(cx - new_w / 2),
            y=int(cy - new_h / 2),
            width=int(new_w),
            height=int(new_h),
        ).clipped(width, height)


@dataclass(frozen=True)
class DetectionResult:
    """Outcome of character detection on one frame."""

    box: BoundingBox
    source: str  # "auto" or "user"
    confidence: float  # blob area / frame area, 0 for user boxes
    mask: np.ndarray | None  # proposal mask (uint8, 0/255), if produced


def detect_character_box(
    frame: np.ndarray,
    user_box: BoundingBox | None = None,
    model_name: str = "u2net_human_seg",
) -> DetectionResult:
    """Detect the player character in a single frame.

    Args:
        frame: BGR image (OpenCV convention).
        user_box: When given, returned directly (validated against the
            frame) without running the model.
        model_name: rembg segmentation model to use for auto detection.

    Returns:
        DetectionResult with the character bounding box.

    Raises:
        DetectionError: If the frame is empty, the user box is invalid,
            or automatic detection finds no plausible character.
    """
    if frame is None or frame.size == 0:
        raise DetectionError("Cannot detect on an empty frame")
    height, width = frame.shape[:2]

    if user_box is not None:
        box = user_box.clipped(width, height)
        return DetectionResult(box=box, source="user", confidence=0.0, mask=None)

    proposal = _propose_person_mask(frame, model_name)
    if proposal is None:
        raise DetectionError(
            "Automatic detection found no usable person region; "
            "provide a bounding box manually"
        )

    box, fill = _largest_component_box(proposal)
    if box is None:
        raise DetectionError(
            "Automatic detection found no plausible character blob; "
            "provide a bounding box manually"
        )

    return DetectionResult(
        box=box,
        source="auto",
        confidence=fill,
        mask=proposal,
    )


def _propose_person_mask(frame: np.ndarray, model_name: str) -> np.ndarray | None:
    """Run the human segmentation model, return a 0/255 mask or None."""
    try:
        from rembg import new_session, remove
        from PIL import Image
    except ImportError as exc:
        raise DetectionError(
            "rembg is required for automatic detection. "
            "Install it (see README) or pass a user bounding box."
        ) from exc

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    try:
        session = new_session(model_name)
        mask = remove(image, session=session, only_mask=True)
    except Exception as exc:  # rembg raises bare exceptions on bad input
        raise DetectionError(f"Segmentation model failed: {exc}") from exc

    arr = np.array(mask)
    if arr.ndim != 2 or arr.size == 0:
        return None
    return (arr > 127).astype(np.uint8) * 255


def _largest_component_box(
    mask: np.ndarray,
) -> tuple[BoundingBox | None, float]:
    """Find the largest connected component's box and its fill ratio."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None, 0.0
    # stats: [x, y, w, h, area], label 0 is background.
    # Indices per OpenCV docs: 0=x, 1=y, 2=w, 3=h, 4=area
    # (cv2.CC_STAT_* constants are absent in some OpenCV 5 builds).
    best = max(range(1, count), key=lambda i: stats[i, 4])
    x, y, w, h, area = (int(stats[best, i]) for i in range(5))
    frame_area = mask.shape[0] * mask.shape[1]
    if area < MIN_AREA_FRACTION * frame_area:
        return None, 0.0
    box_area = w * h
    fill = area / box_area if box_area else 0.0
    if fill < MIN_BOX_FILL:
        return None, 0.0
    return BoundingBox(x=int(x), y=int(y), width=int(w), height=int(h)), fill


def load_user_box(path: Path) -> BoundingBox:
    """Load a user bounding box from a JSON file.

    Expected shape: {"x": int, "y": int, "width": int, "height": int}
    """
    import json

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DetectionError(f"Failed to read user box {path}: {exc}") from exc
    try:
        return BoundingBox(
            x=int(payload["x"]),
            y=int(payload["y"]),
            width=int(payload["width"]),
            height=int(payload["height"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DetectionError(
            f"User box {path} must contain integer x, y, width, height"
        ) from exc
