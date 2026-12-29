"""Finds exposed 18+ body parts with NudeNet, offline.

Only parts that are visibly nude are reported. Covered parts, and parts that are
not 18+ such as feet or belly, are ignored. The class has the same methods as
FaceDetector, so the same tracking follows both through a video.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .detector import Face

MODEL_PATH = Path(__file__).parent / "models" / "nudenet_320n.onnx"
PARTS = {"breasts": "Breasts", "genitals": "Genitals", "buttocks": "Buttocks", "male_chest": "Male chest"}
# Column in the model's output -> our name.
_CLASSES = {2: "buttocks", 3: "breasts", 4: "genitals", 5: "male_chest", 6: "buttocks", 14: "genitals"}
SIZE = 320


def merge_parts(parts: list[Face]) -> list[Face]:
    """Drop duplicates of the same part found in different crops."""
    kept: list[Face] = []
    for part in sorted(parts, key=lambda p: p.score, reverse=True):
        for other in kept:
            ix = min(part.x + part.w, other.x + other.w) - max(part.x, other.x)
            iy = min(part.y + part.h, other.y + other.h) - max(part.y, other.y)
            smaller = min(part.w * part.h, other.w * other.h)
            if part.kind == other.kind and ix > 0 and iy > 0 and ix * iy > 0.5 * smaller:
                break
        else:
            kept.append(part)
    return kept


class BodyDetector:
    sure = 0.55  # a single sighting this confident is believed

    def __init__(self, face_threshold: float = 0.6):
        # Shares the sensitivity slider. A miss is worse than a false match here,
        # and this model gives lower scores than the face model.
        self.threshold = float(np.clip(face_threshold * 0.5, 0.15, 0.6))
        self._frames = 0
        model = np.frombuffer(MODEL_PATH.read_bytes(), np.uint8)
        self._net = cv2.dnn.readNetFromONNX(model)

    def _scan(self, frame: np.ndarray, box, least: float) -> list[Face]:
        """Search one square crop, given as (x, y, side) in the frame."""
        x0, y0, side = box
        height, width = frame.shape[:2]
        ax, ay, bx, by = max(0, x0), max(0, y0), min(width, x0 + side), min(height, y0 + side)
        if bx - ax < 16 or by - ay < 16:
            return []
        square = np.zeros((SIZE, SIZE, 3), np.uint8)
        k = SIZE / side
        left, top = round((ax - x0) * k), round((ay - y0) * k)
        w, h = min(SIZE - left, max(1, round((bx - ax) * k))), min(SIZE - top, max(1, round((by - ay) * k)))
        how = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
        square[top : top + h, left : left + w] = cv2.resize(frame[ay:by, ax:bx], (w, h), interpolation=how)
        self._net.setInput(cv2.dnn.blobFromImage(square, 1 / 255, swapRB=True))
        rows = self._net.forward()[0].T
        scores = rows[:, 4:][:, list(_CLASSES)]
        best = scores.argmax(1)
        score = scores.max(1)
        names = list(_CLASSES.values())
        parts = []
        for i in np.flatnonzero(score >= least):
            cx, cy, pw, ph = (float(v) / k for v in rows[i, :4])
            part = Face.from_box(cx - pw / 2 + x0, cy - ph / 2 + y0, pw, ph)
            part.manual, part.score, part.kind = False, float(score[i]), names[best[i]]
            parts.append(part)
        return merge_parts(parts)

    @staticmethod
    def _tiles(frame: np.ndarray) -> list[tuple[int, int, int]]:
        """Overlapping close-ups, because the model sees only 320 pixels."""
        height, width = frame.shape[:2]
        side = round(max(height, width) * 0.6)
        spots = lambda size: [0] if size <= side else [0, (size - side) // 2, size - side]
        return [(x, y, side) for y in spots(height) for x in spots(width)]

    def detect_photo(self, frame: np.ndarray) -> list[Face]:
        whole = (0, 0, max(frame.shape[:2]))
        found = [p for box in [whole, *self._tiles(frame)] for p in self._scan(frame, box, self.threshold)]
        return sorted(merge_parts(found), key=lambda p: p.x)

    def detect_video(self, frame: np.ndarray, least: float | None = None) -> list[Face]:
        """The whole frame, plus one close-up per frame, taking turns."""
        least = self.threshold if least is None else min(self.threshold, 0.15)
        tiles = self._tiles(frame)
        tile = tiles[self._frames % len(tiles)]
        self._frames += 1
        found = self._scan(frame, (0, 0, max(frame.shape[:2])), least) + self._scan(frame, tile, least)
        return sorted(merge_parts(found), key=lambda p: p.x)

    def look_near(self, frame: np.ndarray, part: Face, _angle: float) -> Face | None:
        side = round(max(part.box_w, part.box_h, 40) * 4)
        cx, cy = part.centre
        found = self._scan(frame, (round(cx - side / 2), round(cy - side / 2), side), self.threshold * 0.6)
        near = [
            p for p in found if p.kind == part.kind
            and np.hypot(p.centre[0] - cx, p.centre[1] - cy) < max(part.box_w, part.box_h) * 0.7
        ]
        return max(near, key=lambda p: p.score, default=None)
