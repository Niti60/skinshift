"""Mask-based character tracking using optical flow.

Instead of running the U2-Net segmenter on every frame (Phase 3 mode),
this module anchors on one segmentation and propagates the mask forward
with sparse Lucas-Kanade optical flow. Drift is measured with
forward-backward flow consistency and mask-coverage deviation; when
confidence drops the module re-anchors via U2-Net (Phase 3 fallback).

Memory: only the previous grayscale frame, the current mask, and a
bounded keypoint history are held at any time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.detection.character_detector import BoundingBox

# --- Tuning constants ---
MAX_KEYPOINTS: int = 400           # keypoints sampled per anchor
MIN_KEYPOINTS: int = 12            # below this, tracking is unreliable
FB_CHECK_FACTOR: float = 4.0       # forward-backward threshold = factor * median FB error
COVERAGE_DEVIATION: float = 0.60   # relative coverage change triggering re-anchor
LOST_AFTER_FRAMES: int = 5         # consecutive lost frames before giving up
SMOOTHING_WINDOW: int = 3          # frames for temporal mask smoothing
GRID_CELLS: int = 4                # grid refinement per axis for non-rigid flow

LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)

FEATURE_PARAMS = dict(
    maxCorners=MAX_KEYPOINTS,
    qualityLevel=0.005,
    minDistance=2,
    blockSize=3,
    useHarrisDetector=True,
    k=0.04,
)


def _grid_sample_keypoints(mask: np.ndarray, count: int) -> np.ndarray:
    """Uniformly sample ``count`` points inside the mask.

    Corner detectors find few points on flat synthetic subjects (and on
    flat-shaded game characters); a grid of mask-interior points gives
    optical flow enough signal to track translation reliably.
    """
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None
    idx = np.linspace(0, len(xs) - 1, min(count, len(xs))).astype(int)
    pts = np.stack([xs[idx], ys[idx]], axis=1).astype(np.float32)
    return pts.reshape(-1, 1, 2)


class TrackingError(Exception):
    """Character tracking failed."""


@dataclass(frozen=True)
class TrackState:
    """Tracking outcome for one frame."""

    index: int
    timestamp_seconds: float
    mask: np.ndarray
    box: BoundingBox
    propagated: bool          # True if flow-propagated, False if re-anchored
    confidence: float         # 0..1, forward-backward survival rate
    lost: bool                # True when tracking confidence collapsed


@dataclass
class _TrackerInternals:
    prev_gray: np.ndarray | None = None
    current_mask: np.ndarray | None = None
    anchor_mask: np.ndarray | None = None
    anchor_coverage: float = 0.0
    lost_streak: int = 0
    recent_masks: deque = field(default_factory=lambda: deque(maxlen=SMOOTHING_WINDOW))


class MaskTracker:
    """Propagates a character mask across frames via optical flow."""

    def __init__(self, segment_fn) -> None:
        """Args:
        segment_fn: callable(frame) -> SegmentationResult, used to anchor
            and re-anchor. Typically wraps Phase 3 segmentation.
        """
        self._segment_fn = segment_fn
        self._state = _TrackerInternals()

    def reset(self) -> None:
        self._state = _TrackerInternals()

    def anchor(self, frame: np.ndarray, index: int, timestamp: float) -> TrackState:
        """Anchor tracking with a fresh segmentation of ``frame``."""
        result = self._segment_fn(frame)
        self._state.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._state.current_mask = result.mask.copy()
        self._state.anchor_mask = result.mask.copy()
        self._state.anchor_coverage = result.coverage
        self._state.lost_streak = 0
        self._state.recent_masks.clear()
        self._state.recent_masks.append(result.mask)
        return TrackState(
            index=index,
            timestamp_seconds=timestamp,
            mask=result.mask,
            box=result.box,
            propagated=False,
            confidence=1.0,
            lost=False,
        )

    def update(self, frame: np.ndarray, index: int, timestamp: float) -> TrackState:
        """Propagate the mask to ``frame``; re-anchor if drift is too high.

        Raises:
            TrackingError: If called before anchor() or the frame is empty.
        """
        if self._state.prev_gray is None or self._state.current_mask is None:
            raise TrackingError("Call anchor() before update()")
        if frame is None or frame.size == 0:
            raise TrackingError("Cannot track on an empty frame")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        propagated, confidence = self._propagate_mask(gray)
        coverage = self._mask_coverage(propagated)

        drift = abs(coverage - self._state.anchor_coverage) / max(
            self._state.anchor_coverage, 1e-6
        )
        confident = (
            confidence >= 0.5
            and drift <= COVERAGE_DEVIATION
            and coverage > 0.001
        )

        if confident:
            smoothed = self._temporal_smooth(propagated)
            self._state.current_mask = smoothed
            self._state.prev_gray = gray
            self._state.recent_masks.append(smoothed)
            self._state.lost_streak = 0
            box = _mask_to_box(smoothed)
            return TrackState(
                index=index,
                timestamp_seconds=timestamp,
                mask=smoothed,
                box=box,
                propagated=True,
                confidence=confidence,
                lost=False,
            )

        # Drift or occlusion: try re-anchoring via segmentation.
        self._state.lost_streak += 1
        try:
            re_anchored = self.anchor(frame, index, timestamp)
        except Exception:
            re_anchored = None

        if re_anchored is not None and self._state.lost_streak <= LOST_AFTER_FRAMES:
            return re_anchored

        # Still lost: hold the last known mask and report lost.
        held = self._state.current_mask if self._state.current_mask is not None else propagated
        return TrackState(
            index=index,
            timestamp_seconds=timestamp,
            mask=held,
            box=_mask_to_box(held),
            propagated=False,
            confidence=0.0,
            lost=True,
        )

    def _propagate_mask(self, gray: np.ndarray) -> tuple[np.ndarray, float]:
        """Warp the current mask onto ``gray`` using LK optical flow.

        Returns (warped_mask, confidence) where confidence is the
        fraction of keypoints that pass the forward-backward check.
        """
        mask = self._state.current_mask
        prev_gray = self._state.prev_gray
        assert mask is not None and prev_gray is not None

        keypoints = cv2.goodFeaturesToTrack(prev_gray, mask=mask, **FEATURE_PARAMS)
        if keypoints is None or len(keypoints) < MIN_KEYPOINTS:
            keypoints = _grid_sample_keypoints(mask, MAX_KEYPOINTS)
        if keypoints is None or len(keypoints) < MIN_KEYPOINTS:
            return mask, 0.0

        # Forward flow
        next_pts, status_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, gray, keypoints, None, **LK_PARAMS
        )
        # Backward flow
        back_pts, status_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gray, prev_gray, next_pts, None, **LK_PARAMS
        )

        good = status_fwd.ravel().astype(bool) & status_bwd.ravel().astype(bool)
        if good.sum() < MIN_KEYPOINTS:
            return mask, 0.0

        fb_error = np.linalg.norm(
            keypoints[good].reshape(-1, 2) - back_pts[good].reshape(-1, 2), axis=1
        )
        threshold = max(FB_CHECK_FACTOR * float(np.median(fb_error)), 1.0)
        consistent = fb_error < threshold
        confidence = float(consistent.mean()) if consistent.size else 0.0
        if consistent.sum() < MIN_KEYPOINTS:
            return mask, confidence

        src = keypoints[good][consistent].reshape(-1, 2)
        dst = next_pts[good][consistent].reshape(-1, 2)

        warped = self._warp_mask_grid(mask, src, dst)
        return warped, confidence

    def _warp_mask_grid(
        self, mask: np.ndarray, src: np.ndarray, dst: np.ndarray
    ) -> np.ndarray:
        """Warp the mask using a coarse grid of local median flows.

        A single global translation cannot handle rotation or
        non-rigid motion. The mask's bounding box is split into a
        GRID_CELLS x GRID_CELLS grid; each cell's median flow shifts
        that cell's content into the OUTPUT frame (not within the old
        bbox), so the warped mask follows the subject instead of being
        clipped at the previous bbox edge.
        """
        h, w = mask.shape
        xs, ys = np.nonzero(mask)
        if len(xs) == 0:
            return mask
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1

        flow = dst - src
        median_flow = np.median(flow, axis=0)

        warped = np.zeros_like(mask)
        cell_w = max(1, (x1 - x0) // GRID_CELLS)
        cell_h = max(1, (y1 - y0) // GRID_CELLS)

        for gy in range(GRID_CELLS):
            for gx in range(GRID_CELLS):
                cx0 = x0 + gx * cell_w
                cy0 = y0 + gy * cell_h
                cx1 = x1 if gx == GRID_CELLS - 1 else cx0 + cell_w
                cy1 = y1 if gy == GRID_CELLS - 1 else cy0 + cell_h
                if cx1 <= cx0 or cy1 <= cy0:
                    continue

                in_cell = (
                    (src[:, 0] >= cx0) & (src[:, 0] < cx1)
                    & (src[:, 1] >= cy0) & (src[:, 1] < cy1)
                )
                if in_cell.sum() >= 3:
                    cell_flow = np.median(flow[in_cell], axis=0)
                else:
                    cell_flow = median_flow

                dx, dy = int(round(float(cell_flow[0]))), int(round(float(cell_flow[1])))
                sub = mask[cy0:cy1, cx0:cx1]
                h_sub, w_sub = sub.shape

                # Destination rect in the full frame, clipped to bounds.
                ox, oy = cx0 + dx, cy0 + dy
                dst_x0, dst_y0 = max(0, ox), max(0, oy)
                dst_x1, dst_y1 = min(w, ox + w_sub), min(h, oy + h_sub)
                if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
                    continue

                # Corresponding source rect inside the cell.
                src_x0 = dst_x0 - ox
                src_y0 = dst_y0 - oy
                src_x1 = src_x0 + (dst_x1 - dst_x0)
                src_y1 = src_y0 + (dst_y1 - dst_y0)
                warped[dst_y0:dst_y1, dst_x0:dst_x1] = sub[src_y0:src_y1, src_x0:src_x1]

        return warped

    def _temporal_smooth(self, mask: np.ndarray) -> np.ndarray:
        """Smooth the mask boundary over recent frames.

        Uses a median of the last SMOOTHING_WINDOW masks, which removes
        single-frame flicker while preserving silhouette edges (median
        does not blur boundaries the way a mean would).
        """
        self._state.recent_masks.append(mask)
        if len(self._state.recent_masks) < 2:
            return mask
        stack = np.stack(list(self._state.recent_masks), axis=0)
        median = np.median(stack > 0, axis=0).astype(np.uint8) * 255
        # Morphological open/close to clean isolated pixels without
        # eroding real silhouette detail.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        median = cv2.morphologyEx(median, cv2.MORPH_OPEN, kernel)
        median = cv2.morphologyEx(median, cv2.MORPH_CLOSE, kernel)
        return median

    @staticmethod
    def _mask_coverage(mask: np.ndarray) -> float:
        total = mask.shape[0] * mask.shape[1]
        return float((mask > 0).sum()) / float(total) if total else 0.0


def _mask_to_box(mask: np.ndarray) -> BoundingBox:
    """Tight bounding box around a binary mask."""
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return BoundingBox(x=0, y=0, width=0, height=0)
    return BoundingBox(
        x=int(xs.min()),
        y=int(ys.min()),
        width=int(xs.max() - xs.min() + 1),
        height=int(ys.max() - ys.min() + 1),
    )
