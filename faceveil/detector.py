"""Offline face detection with YuNet.

YuNet is most reliable on faces of roughly 10 to 300 pixels, so each frame is
scanned at two sizes: a large pass for distant faces and a small pass for
close-ups. Overlapping results are merged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "yunet.onnx"

# Where the five points sit in an average upright face box. Used for boxes the
# user draws by hand, which have no detected points.
_TYPICAL_POINTS = np.array(
    [[0.30, 0.40], [0.70, 0.40], [0.50, 0.60], [0.34, 0.78], [0.66, 0.78]], np.float32
)


@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    # Image-left eye, image-right eye, nose, mouth-left, mouth-right.
    points: np.ndarray = field(repr=False)
    score: float = 1.0
    enabled: bool = True
    manual: bool = False

    @classmethod
    def from_box(cls, x: float, y: float, w: float, h: float) -> "Face":
        points = _TYPICAL_POINTS * [w, h] + [x, y]
        return cls(x, y, w, h, points.astype(np.float32), manual=True)

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


def iou(a: Face, b: Face) -> float:
    ix = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    iy = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / (a.w * a.h + b.w * b.h - inter)


def merge(faces: list[Face], threshold: float = 0.35) -> list[Face]:
    """Drop duplicates, keeping the most confident box for each face."""
    kept: list[Face] = []
    for face in sorted(faces, key=lambda f: f.score, reverse=True):
        if all(iou(face, other) < threshold for other in kept):
            kept.append(face)
    return kept


class FaceDetector:
    VIDEO_SIZES = (1280, 480)
    IMAGE_SIZES = (2560, 1280, 480)

    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold
        # Loading from memory avoids OpenCV's trouble with non-English paths.
        model = np.frombuffer(MODEL_PATH.read_bytes(), np.uint8)
        self._net = cv2.FaceDetectorYN.create(
            "onnx", model, np.empty(0, np.uint8), (320, 320), threshold, 0.3, 5000
        )

    def detect(self, frame: np.ndarray, sizes=VIDEO_SIZES) -> list[Face]:
        """Find faces in a BGR image. Results are ordered left to right."""
        height, width = frame.shape[:2]
        longest = max(height, width)
        scales = sorted({min(1.0, size / longest) for size in sizes}, reverse=True)
        found: list[Face] = []
        self._net.setScoreThreshold(self.threshold)
        for scale in scales:
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            resized = frame if scale == 1.0 else cv2.resize(
                frame, size, interpolation=cv2.INTER_AREA
            )
            self._net.setInputSize(size)
            rows = self._net.detect(np.ascontiguousarray(resized))[1]
            for row in rows if rows is not None else ():
                values = row / scale
                found.append(
                    Face(*map(float, values[:4]), values[4:14].reshape(5, 2).copy(), float(row[14]))
                )
        return sorted(merge(found), key=lambda f: f.x)


class HoldFilter:
    """Keep covering a face for a moment after the detector loses it.

    This hides short dropouts. It cannot cover a face before it is first seen;
    that needs the look-ahead tracking planned for stage 2.
    """

    def __init__(self, seconds: float = 0.4):
        self.seconds = seconds
        self._recent: list[tuple[Face, float]] = []

    def update(self, faces: list[Face], time: float) -> list[Face]:
        held = [
            (old, seen)
            for old, seen in self._recent
            if 0 <= time - seen <= self.seconds and all(iou(old, new) < 0.2 for new in faces)
        ]
        self._recent = [(face, time) for face in faces] + held
        return [face for face, _ in self._recent]
