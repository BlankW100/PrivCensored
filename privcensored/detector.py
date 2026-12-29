"""Offline face detection with YuNet.

YuNet is most reliable on faces of roughly 10 to 300 pixels, so each frame is
scanned at two sizes: a large pass for distant faces and a small pass for
close-ups. Overlapping results are merged.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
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
    # Faces found on a turned copy of the picture: how far it was turned
    # (radians) and the size of the box along that direction.
    turn: float = 0.0
    box_w: float = 0.0
    box_h: float = 0.0
    person: int = -1  # number given by tracking
    seen: float = 0.0  # box width in the searched copy, in pixels

    def __post_init__(self):
        self.box_w = self.box_w or self.w
        self.box_h = self.box_h or self.h

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    def scaled(self, k: float) -> "Face":
        return replace(
            self, x=self.x * k, y=self.y * k, w=self.w * k, h=self.h * k,
            points=self.points * k, box_w=self.box_w * k, box_h=self.box_h * k,
        )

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


def same_face(a: Face, b: Face) -> bool:
    if iou(a, b) > 0.35:
        return True
    (ax, ay), (bx, by) = a.centre, b.centre
    small, large = sorted((max(a.box_w, a.box_h), max(b.box_w, b.box_h)))
    return large < small * 2 and np.hypot(ax - bx, ay - by) < small * 0.4


def merge(faces: list[Face]) -> list[Face]:
    """Drop duplicates, keeping the most confident box for each face."""
    kept: list[Face] = []
    for face in sorted(faces, key=lambda f: f.score, reverse=True):
        if not any(same_face(face, other) for other in kept):
            kept.append(face)
    return kept


def drop_unconfirmed(faces: list[Face]) -> list[Face]:
    """Remove large, unsure matches that a smaller copy of the picture lacks.

    A real close-up face is easier to find in the smaller copy. Something like a
    shirt front that only looks like a face when zoomed in is not.
    """
    return [
        f for f in faces
        if f.seen < 110 or f.score > 0.85
        or any(o.seen < f.seen * 0.7 and o.score > 0.5 and same_face(o, f) for o in faces)
    ]


class FaceDetector:
    """YuNet only understands fairly upright faces. Past about 30 degrees of tilt
    its eye and mouth points go wrong, and past 40 it finds nothing. Turned
    copies of the picture are searched as well, and the best match wins.
    """

    VIDEO_SIZES = (1280, 480)
    PHOTO_SIZES = (2560, 1280, 480)
    TURNS = (45, -45, 90, -90, 135, -135, 180)
    VIDEO_TURNS = (45, -45, 90, -90)

    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold
        self._frames = 0
        # Loading from memory avoids OpenCV's trouble with non-English paths.
        model = np.frombuffer(MODEL_PATH.read_bytes(), np.uint8)
        self._net = cv2.FaceDetectorYN.create(
            "onnx", model, np.empty(0, np.uint8), (320, 320), threshold, 0.3, 5000
        )

    def _scan(self, frame: np.ndarray, longest: int, degrees: float = 0, offset=(0, 0),
              least: float | None = None) -> list[Face]:
        """One search of the frame, resized to `longest` and turned by `degrees`."""
        height, width = frame.shape[:2]
        scale = min(1.0, longest / max(height, width))
        turn = np.radians(degrees)
        cos, sin = np.cos(turn), np.sin(turn)
        # The added 1e-6 stops rounding noise from adding an extra pixel row.
        out_w = max(1, int(np.ceil((abs(cos) * width + abs(sin) * height) * scale - 1e-6)))
        out_h = max(1, int(np.ceil((abs(sin) * width + abs(cos) * height) * scale - 1e-6)))
        if degrees:
            # Turning the picture by -turn makes a face tilted by +turn upright.
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            sh, sw = small.shape[:2]
            m = np.array([[cos, sin, 0], [-sin, cos, 0]], np.float64)
            m[:, 2] = np.array([out_w, out_h]) / 2 - m[:, :2] @ [sw / 2, sh / 2]
            picture = cv2.warpAffine(small, m, (out_w, out_h))
        elif scale < 1:
            picture = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        else:
            picture = np.ascontiguousarray(frame)

        self._net.setInputSize((out_w, out_h))
        # Turned copies are more likely to show false faces, so ask for more.
        if least is None:
            least = min(0.95, self.threshold + (0.1 if degrees else 0))
        self._net.setScoreThreshold(least)
        rows = self._net.detect(picture)[1]
        faces = []
        back = np.array([[cos, -sin], [sin, cos]])

        def to_frame(points):
            points = np.asarray(points, np.float64) - [out_w / 2, out_h / 2]
            return points @ back.T / scale + [width / 2 + offset[0], height / 2 + offset[1]]

        for row in rows if rows is not None else ():
            x, y, w, h = map(float, row[:4])
            points = to_frame(row[4:14].reshape(5, 2)).astype(np.float32)
            corners = to_frame([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
            (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
            faces.append(
                Face(float(x0), float(y0), float(x1 - x0), float(y1 - y0), points, float(row[14]),
                     turn=float(turn), box_w=w / scale, box_h=h / scale, seen=w)
            )
        return faces

    def _refine(self, frame: np.ndarray, face: Face) -> list[Face]:
        """Search around one doubtful face at a few angles to correct its points."""
        reach = max(face.box_w, face.box_h)
        cx, cy = face.centre
        x0, y0 = max(0, int(cx - reach)), max(0, int(cy - reach))
        crop = frame[y0 : int(cy + reach) + 1, x0 : int(cx + reach) + 1]
        if min(crop.shape[:2]) < 16:
            return []
        found = [f for d in (30, -30, 60, -60) for f in self._scan(crop, 224, d, (x0, y0))]
        return [f for f in found if same_face(f, face)]

    @staticmethod
    def _doubtful(face: Face) -> bool:
        dx, dy = face.points[1] - face.points[0]
        return face.score < 0.8 or abs(np.degrees(np.arctan2(dy, dx))) > 18

    def detect_photo(self, frame: np.ndarray) -> list[Face]:
        """Thorough search. Results are ordered left to right."""
        longest = max(frame.shape[:2])
        sizes = sorted({min(size, longest) for size in self.PHOTO_SIZES})
        found = [f for size in sizes for f in self._scan(frame, size)]
        found += [f for d in self.TURNS for size in sizes[:2] for f in self._scan(frame, size, d)]
        found = drop_unconfirmed(found)
        for face in merge(found):
            if face.box_h > 24 and self._doubtful(face) and not face.turn:
                found += self._refine(frame, face)
        return sorted(merge(found), key=lambda f: f.x)

    def detect_video(self, frame: np.ndarray, least: float | None = None) -> list[Face]:
        """Fast search. Each frame also tries one turned copy, taking turns.

        `least` also returns weaker matches, for tracking to judge.
        """
        longest = max(frame.shape[:2])
        sizes = {min(size, longest) for size in self.VIDEO_SIZES}
        low = None if least is None else min(least, self.threshold)
        found = [f for size in sizes for f in self._scan(frame, size, least=low)]
        turn = self.VIDEO_TURNS[self._frames % len(self.VIDEO_TURNS)]
        self._frames += 1
        found = drop_unconfirmed(found + self._scan(frame, 640, turn))
        doubtful = [
            f for f in merge(found)
            if f.box_h > 50 and f.score >= self.threshold and self._doubtful(f)
        ]
        for face in sorted(doubtful, key=lambda f: -f.box_h)[:4]:
            found += self._refine(frame, face)
        return sorted(merge(found), key=lambda f: f.x)

    def look_near(self, frame: np.ndarray, face: Face, angle: float) -> Face | None:
        """Search closely where a face should be, turned to its last known tilt."""
        reach = max(face.box_w, face.box_h) * 1.1
        cx, cy = face.centre
        x0, y0 = max(0, int(cx - reach)), max(0, int(cy - reach))
        crop = frame[y0 : max(0, int(cy + reach) + 1), x0 : max(0, int(cx + reach) + 1)]
        if min(crop.shape[:2]) < 16:
            return None
        least = min(0.45, self.threshold)
        found = [
            f for f in self._scan(crop, 224, float(np.degrees(angle)), (x0, y0), least)
            if same_face(f, face)
        ]
        return max(found, key=lambda f: f.score, default=None)


class HoldFilter:
    """Keep covering a face for a moment after the detector loses it.

    Used only for the live preview while a video is still being searched.
    Exports use the full tracking in tracking.py.
    """

    def __init__(self, seconds: float = 0.4):
        self.seconds = seconds
        self._recent: list[tuple[Face, float]] = []

    def update(self, faces: list[Face], time: float) -> list[Face]:
        held = [
            (old, seen)
            for old, seen in self._recent
            if 0 <= time - seen <= self.seconds and not any(iou(old, new) > 0.2 or same_face(old, new) for new in faces)
        ]
        self._recent = [(face, time) for face in faces] + held
        return [face for face, _ in self._recent]
