"""Offline face detection with two models, YuNet and CenterFace.

YuNet is fast and places the eyes precisely. CenterFace finds faces that YuNet
misses, above all people wearing masks.

YuNet is most reliable on faces of roughly 10 to 300 pixels, so each frame is
scanned at two sizes: a large pass for distant faces and a small pass for
close-ups. Overlapping results are merged.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .engine import Net

MODEL_PATH = Path(__file__).parent / "models" / "yunet.onnx"

# Where the five points sit in an average upright face box. Used for boxes the
# user draws by hand, which have no detected points.
_TYPICAL_POINTS = np.array(
    [[0.30, 0.40], [0.70, 0.40], [0.50, 0.60], [0.34, 0.78], [0.66, 0.78]], np.float32
)


class Nudge(NamedTuple):
    """A hand-made change to a cover, relative to the face, so it moves along."""

    dx: float = 0.0  # in face widths, along the head's tilt
    dy: float = 0.0
    sx: float = 1.0  # size
    sy: float = 1.0
    turn: float = 0.0  # radians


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
    forced: bool = False  # 18+: covered by hand, although the look leaves this kind out
    manual: bool = False
    # Faces found on a turned copy of the picture: how far it was turned
    # (radians) and the size of the box along that direction.
    turn: float = 0.0
    box_w: float = 0.0
    box_h: float = 0.0
    person: int = -1  # number given by tracking
    second: float = 0.0  # what the other model thinks, 0 if not asked or no
    unsure: bool = False  # the searches disagree about where the eyes are
    kind: str = "face"  # or a body part, see body.py
    # The user's own changes to a cover: region -> Nudge.
    adjust: dict[str, "Nudge"] = field(default_factory=dict)
    center: bool = False  # found by CenterFace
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
    if a.kind != b.kind:
        return False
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


def mark_unsure(kept: list[Face], found: list[Face]) -> list[Face]:
    """Flag faces whose eyes were placed differently by an almost equal match.

    This happens with masks, hands and faces lying down. An eye or mouth bar
    would then be a guess, so the whole face is covered instead.
    """
    for face in kept:
        size = min(face.box_w, face.box_h)
        eyes = face.points[:2].mean(0)
        face.unsure = any(
            other.score > face.score - 0.08
            and same_face(other, face)
            and np.hypot(*(other.points[:2].mean(0) - eyes)) > 0.35 * size
            for other in found if other is not face
        )
    return kept


def _tilt(face: Face) -> float:
    """Degrees, from the line between the eyes."""
    dx, dy = np.subtract(face.points[1], face.points[0])
    return float(np.degrees(np.arctan2(dy, dx)))


def _turned_by(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


class FaceDetector:
    """YuNet only understands fairly upright faces. Past about 30 degrees of tilt
    its eye and mouth points go wrong, and past 40 it finds nothing. Turned
    copies of the picture are searched as well, and the best match wins.
    """

    sure = 0.75  # a single sighting this confident is believed
    VIDEO_SIZES = (1280, 480)
    PHOTO_SIZES = (2560, 1280, 480)
    SCORES = (0.0, 0.15, 0.35, 1.0), (0.0, 0.35, 0.6, 0.95)  # CenterFace -> YuNet
    TURNS = (45, -45, 90, -90, 135, -135, 180)
    VIDEO_TURNS = (45, -45, 90, -90)

    def __init__(self, threshold: float = 0.6, light: bool = False, gpu: bool = False,
                 streams: bool = False):
        self.threshold = threshold
        self.light = light  # videos: YuNet searches, CenterFace only gives second opinions
        self._frames = 0
        # Loading from memory avoids OpenCV's trouble with non-English paths.
        model = np.frombuffer(MODEL_PATH.read_bytes(), np.uint8)
        self._net = cv2.FaceDetectorYN.create(
            "onnx", model, np.empty(0, np.uint8), (320, 320), threshold, 0.3, 5000
        )
        self._center = Net("centerface.onnx", gpu, streams)

    @staticmethod
    def _turned(frame: np.ndarray, longest: int, degrees: float, offset):
        """A copy resized to `longest` and turned, and the way back to the frame."""
        height, width = frame.shape[:2]
        scale = min(1.0, longest / max(height, width))
        turn = np.radians(degrees)
        cos, sin = np.cos(turn), np.sin(turn)
        # The added 1e-6 stops rounding noise from adding an extra pixel row.
        out_w = max(1, int(np.ceil((abs(cos) * width + abs(sin) * height) * scale - 1e-6)))
        out_h = max(1, int(np.ceil((abs(sin) * width + abs(cos) * height) * scale - 1e-6)))
        if degrees:
            # Turning the picture by -turn makes a face tilted by +turn upright.
            size = max(1, round(width * scale)), max(1, round(height * scale))
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            sh, sw = small.shape[:2]
            m = np.array([[cos, sin, 0], [-sin, cos, 0]], np.float64)
            m[:, 2] = np.array([out_w, out_h]) / 2 - m[:, :2] @ [sw / 2, sh / 2]
            picture = cv2.warpAffine(small, m, (out_w, out_h))
        elif scale < 1:
            picture = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        else:
            picture = np.ascontiguousarray(frame)
        back = np.array([[cos, -sin], [sin, cos]])

        def to_frame(points):
            points = np.asarray(points, np.float64) - [out_w / 2, out_h / 2]
            return points @ back.T / scale + [width / 2 + offset[0], height / 2 + offset[1]]

        def face(x, y, w, h, points, score) -> Face:
            corners = to_frame([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
            (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
            return Face(
                float(x0), float(y0), float(x1 - x0), float(y1 - y0), to_frame(points).astype(np.float32),
                float(score), turn=float(turn), box_w=float(w / scale), box_h=float(h / scale), seen=float(w),
            )

        return picture, face

    def _least(self, degrees: float) -> float:
        # Turned copies are more likely to show false faces, so ask for more.
        return min(0.95, self.threshold + (0.1 if degrees else 0))

    def _scan(self, frame: np.ndarray, longest: int, degrees: float = 0, offset=(0, 0),
              least: float | None = None) -> list[Face]:
        """One search with YuNet."""
        picture, face = self._turned(frame, longest, degrees, offset)
        self._net.setInputSize(picture.shape[1::-1])
        self._net.setScoreThreshold(self._least(degrees) if least is None else least)
        rows = self._net.detect(picture)[1]
        return [
            face(*map(float, row[:4]), row[4:14].reshape(5, 2), row[14])
            for row in (rows if rows is not None else ())
        ]

    def _scan_center(self, frame: np.ndarray, longest: int, degrees: float = 0, offset=(0, 0),
                     least: float | None = None) -> list[Face]:
        """One search with CenterFace."""
        picture, face = self._turned(frame, longest, degrees, offset)
        h, w = picture.shape[:2]
        in_h, in_w = -(-h // 32) * 32, -(-w // 32) * 32  # the model needs multiples of 32
        blob = cv2.dnn.blobFromImage(picture, 1.0, (in_w, in_h), swapRB=True)
        heat, size, shift, marks = self._center.run(blob, whole=longest >= 640)
        kx, ky = w / in_w, h / in_h
        least = self.threshold + (0.04 if degrees else 0) if least is None else least
        faces = []
        # Its scores run lower: 0.35 means about what 0.6 means for YuNet.
        for y, x in zip(*np.where(heat[0, 0] >= max(0.15, np.interp(least, *self.SCORES[::-1])))):
            score = float(np.interp(heat[0, 0, y, x], *self.SCORES))
            bh, bw = np.exp(size[0, 0, y, x]) * 4, np.exp(size[0, 1, y, x]) * 4
            left = (x + shift[0, 1, y, x] + 0.5) * 4 - bw / 2
            top = (y + shift[0, 0, y, x] + 0.5) * 4 - bh / 2
            points = [
                [(left + marks[0, 2 * k + 1, y, x] * bw) * kx, (top + marks[0, 2 * k, y, x] * bh) * ky]
                for k in range(5)
            ]
            faces.append(face(left * kx, top * ky, bw * kx, bh * ky, points, score))
            faces[-1].center = True
        return merge(faces)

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

    def confirm(self, frame: np.ndarray, face: Face) -> bool:
        """Do both models see a face here?

        YuNet alone takes some bags, shirts and patterns for tilted faces, with
        high scores. Seen upright and close up, CenterFace rarely agrees.
        """
        need = min(0.5, self.threshold - 0.1)
        if face.second < need:
            dx, dy = face.points[1] - face.points[0]
            angles = {round(float(np.degrees(face.turn))), round(float(np.degrees(np.arctan2(dy, dx))))}
            for reach in (1.1, 1.8):
                r = max(face.box_w, face.box_h) * reach
                (cx, cy) = face.centre
                x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
                crop = frame[y0 : max(0, int(cy + r) + 1), x0 : max(0, int(cx + r) + 1)]
                if min(crop.shape[:2]) < 8:
                    continue
                k = max(1.0, 200 / max(crop.shape[:2]))
                if k > 1:
                    crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
                same = face.scaled(k)
                for angle in angles:
                    for other in self._scan_center(crop, 224, angle, (x0 * k, y0 * k), max(0.2, need - 0.1)):
                        if same_face(other, same):
                            face.second = max(face.second, other.score)
                if face.second >= need:
                    break
        return face.second >= need

    @staticmethod
    def _add_second(kept: list[Face], found: list[Face]) -> list[Face]:
        """Note where the full-picture searches of both models already agree."""
        for face in kept:
            face.second = max((f.score for f in found if f.center and same_face(f, face)), default=0.0)
        return kept

    def detect_photo(self, frame: np.ndarray) -> list[Face]:
        """Thorough search. Results are ordered left to right."""
        longest = max(frame.shape[:2])
        sizes = sorted({min(size, longest) for size in self.PHOTO_SIZES})
        found = [f for size in sizes for f in self._scan(frame, size)]
        found += [f for d in self.TURNS for size in sizes[:2] for f in self._scan(frame, size, d)]
        for size in sorted({min(size, longest) for size in (1280, 640, 400)}):
            found += self._scan_center(frame, size)
            if size <= 640:
                found += [f for d in self.TURNS for f in self._scan_center(frame, size, d)]
        found = drop_unconfirmed(found)
        for face in merge(found):
            if face.box_h > 24 and self._doubtful(face) and not face.turn:
                found += self._refine(frame, face)
        kept = self._add_second(mark_unsure(merge(found), found), found)
        return sorted((f for f in kept if self.confirm(frame, f)), key=lambda f: f.x)

    def set_turn(self, number: int) -> None:
        """Frames take turns with some searches. Say which turn is next."""
        self._frames = number

    def detect_video(self, frame: np.ndarray, least: float | None = None) -> list[Face]:
        """Fast search. Each frame also tries one turned copy, taking turns.

        `least` also returns weaker and unconfirmed matches, for tracking to judge.
        """
        longest = max(frame.shape[:2])
        sizes = {min(size, longest) for size in self.VIDEO_SIZES}
        low = None if least is None else min(least, self.threshold)
        found = [f for size in sizes for f in self._scan(frame, size, least=low)]
        turn = self.VIDEO_TURNS[self._frames % len(self.VIDEO_TURNS)]
        self._frames += 1
        found += self._scan(frame, 640, turn)
        if not self.light:
            found += self._scan_center(frame, 640, least=low)
        found = drop_unconfirmed(found)
        if self.light and len(merge(found)) > 3:
            # For a crowd, one look at everyone is quicker than one at each.
            found += self._scan_center(frame, 640, least=low)
        kept = self._add_second(merge(found), found)
        for face in sorted(kept, key=lambda f: -f.box_h)[:8]:
            level = abs(_tilt(face)) < 6 and any(
                f.center and not f.turn and abs(_tilt(f)) < 6 and same_face(f, face) for f in found
            )
            if not level and face.box_h > 36 and face.score >= self.threshold * 0.5:
                kept[next(i for i, f in enumerate(kept) if f is face)] = self._level(frame, face)
        if least is None:
            kept = [f for f in kept if self.confirm(frame, f)]
        return sorted(kept, key=lambda f: f.x)

    def _level(self, frame: np.ndarray, face: Face) -> Face:
        """Correct the tilt of a face.

        YuNet finds tilted faces but mostly places the points as if the head
        were upright in the picture it was shown. CenterFace reads the tilt
        well, and better the closer the view is to upright, so ask it again
        with its own answer. Then let YuNet place the points in that view.
        """
        if face.points is None:
            return face
        crop, corner = self._around(frame, face)
        if min(crop.shape[:2]) < 16:
            return face
        first = angle = _tilt(face)

        def read(angle: float) -> tuple[float, float] | None:
            seen = [
                f for f in self._scan_center(crop, 160, angle, corner, 0.2)
                if f.points is not None and same_face(f, face)
            ]
            best = max(seen, key=lambda f: f.score, default=None)
            return best and (best.score, _tilt(best))

        for _ in range(4):
            # If it is too far off to be seen, try from both sides.
            answer = read(angle) or max(filter(None, (read(angle - 30), read(angle + 30))), default=None)
            if not answer:
                return face
            before, angle = angle, answer[1]
            if _turned_by(angle, before) < 4:
                break
        if _turned_by(angle, first) < 4:
            return face
        views = [f for f in self._scan(crop, 224, angle, corner, min(0.45, self.threshold)) if same_face(f, face)]
        better = max(views, key=lambda f: f.score, default=None)
        if better is None or better.score < face.score - 0.15 or _turned_by(_tilt(better), angle) > 15:
            return face
        better.score = max(better.score, face.score)
        better.second = face.second
        return better

    @staticmethod
    def _around(frame: np.ndarray, face: Face) -> tuple[np.ndarray, tuple[int, int]]:
        reach = max(face.box_w, face.box_h) * 1.1
        cx, cy = face.centre
        x0, y0 = max(0, int(cx - reach)), max(0, int(cy - reach))
        return frame[y0 : max(0, int(cy + reach) + 1), x0 : max(0, int(cx + reach) + 1)], (x0, y0)

    def look_near(self, frame: np.ndarray, face: Face, angle: float) -> Face | None:
        """Search closely where a face should be, turned to its last known tilt."""
        crop, corner = self._around(frame, face)
        if min(crop.shape[:2]) < 16:
            return None
        least = min(0.45, self.threshold)
        where = (crop, 224, float(np.degrees(angle)), corner, least)
        found = [f for f in self._scan(*where) if same_face(f, face)]
        if not found:
            found = [f for f in self._scan_center(*where) if same_face(f, face)]
        best = max(found, key=lambda f: f.score, default=None)
        return best and self._level(frame, best)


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
