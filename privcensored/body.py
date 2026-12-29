"""Finds exposed 18+ body parts with NudeNet, offline.

Only parts that are visibly nude are reported. Covered parts, and parts that are
not 18+ such as feet or belly, are ignored. The class has the same methods as
FaceDetector, so the same tracking follows both through a video.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

from .detector import Face
from .engine import MODELS, Net

PARTS = {"breasts": "Breasts", "genitals": "Genitals", "buttocks": "Buttocks", "male_chest": "Male chest"}
# Column in the model's output -> our name.
_CLASSES = {2: "buttocks", 3: "breasts", 4: "genitals", 5: "male_chest", 6: "buttocks", 14: "genitals"}
_BREAST, _MALE_CHEST, _FACE_FEMALE, _FACE_MALE = 3, 5, 1, 12
CHESTS = ("breasts", "male_chest")
# Things the model knows that are not 18+, but get mistaken for it: faces, feet,
# armpits, bellies and covered parts.
_HARMLESS = [i for i in range(18) if i not in _CLASSES]
# NudeNet's larger model. It helps to find parts and checks them, if chosen.
BIG_MODEL = "nudenet_640m.onnx"


def has_big_model() -> bool:
    return (MODELS / BIG_MODEL).is_file()


class _BigNet:
    """The larger model takes a few hundred MB, so there is only one, shared by
    all searches. They take turns."""

    _lock = threading.Lock()
    _nets: dict[tuple, _BigNet] = {}

    def __init__(self, gpu: bool):
        self._net, self._turn = Net(BIG_MODEL, gpu), threading.Lock()

    def run(self, blob: np.ndarray, whole: bool = False):
        with self._turn:
            return self._net.run(blob, whole)

    @classmethod
    def get(cls, gpu: bool) -> _BigNet:
        path = MODELS / BIG_MODEL
        key = (path, path.stat().st_mtime, gpu)
        with cls._lock:
            if key not in cls._nets:
                cls._nets.clear()
                cls._nets[key] = cls(gpu)
            return cls._nets[key]


def same_sort(a: str, b: str) -> bool:
    """The model often mixes up its two chest labels, so they count as one."""
    return a == b or (a in CHESTS and b in CHESTS)


def merge_parts(parts: list[Face]) -> list[Face]:
    """Drop duplicates of the same part found in different crops."""
    kept: list[Face] = []
    for part in sorted(parts, key=lambda p: p.score, reverse=True):
        for other in kept:
            ix = min(part.x + part.w, other.x + other.w) - max(part.x, other.x)
            iy = min(part.y + part.h, other.y + other.h) - max(part.y, other.y)
            smaller = min(part.w * part.h, other.w * other.h)
            if same_sort(part.kind, other.kind) and ix > 0 and iy > 0 and ix * iy > 0.45 * smaller:
                if part.kind == "breasts":
                    other.kind = "breasts"  # when in doubt, the one that gets covered
                break
        else:
            kept.append(part)
    return kept


def pair_chests(parts: list[Face]) -> list[tuple[Face, Face | None]]:
    """Match the two sides of each chest. The left one comes first."""
    chests = [p for p in parts if p.kind in CHESTS]
    options = []
    for i, a in enumerate(chests):
        for j in range(i + 1, len(chests)):
            b = chests[j]
            small, large = sorted((max(a.box_w, a.box_h), max(b.box_w, b.box_h)))
            gap = np.hypot(a.centre[0] - b.centre[0], a.centre[1] - b.centre[1])
            if large < small * 2 and 0.35 * large < gap < 2.2 * large:
                options.append((gap / large + large / small, i, j))
    mate: dict[int, int] = {}
    for _, i, j in sorted(options):
        if i not in mate and j not in mate:
            mate[i], mate[j] = j, i
    pairs = []
    for i, part in enumerate(chests):
        if i not in mate:
            pairs.append((part, None))
        elif i < mate[i]:
            pairs.append(tuple(sorted((part, chests[mate[i]]), key=lambda p: p.centre[0])))
    return pairs


class BodyDetector:
    sure = 0.55  # a single sighting this confident is believed

    def __init__(self, face_threshold: float = 0.6, light: bool = False, gpu: bool = False,
                 large: bool = False):
        # Shares the sensitivity slider. A miss is worse than a false match here,
        # and this model gives lower scores than the face model.
        self.threshold = float(np.clip(face_threshold * 0.45, 0.12, 0.6))
        self.light = light  # videos: a smaller picture and no close-ups
        self._frames = 0
        self._net = Net("nudenet_320n.onnx", gpu)
        self._gpu = gpu
        self._big_failed = not (large and has_big_model())

    def _scan(self, frame: np.ndarray, box, least: float, size: int = 320, mirror: bool = False,
              whole: bool = False, net: Net | _BigNet | None = None):
        """Search one square crop, given as (x, y, side) in the frame.

        Returns the parts, and the faces as (x, y, female score, male score).
        """
        x0, y0, side = box
        height, width = frame.shape[:2]
        ax, ay, bx, by = max(0, x0), max(0, y0), min(width, x0 + side), min(height, y0 + side)
        if bx - ax < 16 or by - ay < 16:
            return [], []
        square = np.zeros((size, size, 3), np.uint8)
        k = size / side
        left, top = round((ax - x0) * k), round((ay - y0) * k)
        w, h = min(size - left, max(1, round((bx - ax) * k))), min(size - top, max(1, round((by - ay) * k)))
        how = cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
        square[top : top + h, left : left + w] = cv2.resize(frame[ay:by, ax:bx], (w, h), interpolation=how)
        if mirror:
            square = np.ascontiguousarray(square[:, ::-1])
        rows = (net or self._net).run(cv2.dnn.blobFromImage(square, 1 / 255, swapRB=True), whole)[0][0].T
        centres = rows[:, :4].copy()
        if mirror:
            centres[:, 0] = size - centres[:, 0]
        centres /= k
        scores = rows[:, 4:]
        wanted = scores[:, list(_CLASSES)]
        best, score = wanted.argmax(1), wanted.max(1)
        names = list(_CLASSES.values())
        parts = []
        harmless = np.flatnonzero(scores[:, _HARMLESS].max(1) > least)
        for i in np.flatnonzero(score >= least):
            if self._harmless(centres[i], score[i], centres[harmless], scores[harmless][:, _HARMLESS].max(1)):
                continue
            cx, cy, pw, ph = map(float, centres[i])
            part = Face.from_box(cx - pw / 2 + x0, cy - ph / 2 + y0, pw, ph)
            part.manual, part.score, part.kind = False, float(score[i]), names[best[i]]
            if part.kind == "male_chest" and scores[i, _BREAST] > 0.12:
                part.kind = "breasts"
            parts.append(part)
        female, male = scores[:, _FACE_FEMALE], scores[:, _FACE_MALE]
        faces = [
            (float(centres[i, 0] + x0), float(centres[i, 1] + y0), float(female[i]), float(male[i]))
            for i in np.flatnonzero(np.maximum(female, male) > 0.2)
        ]
        return merge_parts(parts), faces

    @staticmethod
    def _harmless(box: np.ndarray, score: float, others: np.ndarray, their_scores: np.ndarray) -> bool:
        """Is the same spot more likely a foot, an armpit, something covered...?"""
        if not len(others):
            return False
        low = np.maximum(box[:2] - box[2:] / 2, others[:, :2] - others[:, 2:] / 2)
        high = np.minimum(box[:2] + box[2:] / 2, others[:, :2] + others[:, 2:] / 2)
        shared = np.prod(np.maximum(high - low, 0), axis=1)
        overlap = shared / (np.prod(box[2:]) + np.prod(others[:, 2:], axis=1) - shared)
        return bool(np.any((overlap > 0.5) & (their_scores > 1.15 * score)))

    @staticmethod
    def _settle(parts: list[Face], faces) -> list[Face]:
        """Decide which bare chests count as male: only with a clearly male face.

        Breasts are often labelled "male chest". Leaving them uncovered would be
        worse than covering a man's chest, which can be uncovered by hand.
        """
        for part in parts:
            if part.kind != "male_chest":
                continue
            (cx, cy), reach = part.centre, max(part.w, part.h) * 5
            near = [(np.hypot(x - cx, y - cy), f, m) for x, y, f, m in faces]
            near = [item for item in near if item[0] < reach]
            if not near:
                part.kind = "breasts"
                continue
            nearest = min(near)[0]
            mine = [item for item in near if item[0] < nearest * 1.3]
            female, male = max(i[1] for i in mine), max(i[2] for i in mine)
            if male < 0.45 or male < 2 * female:
                part.kind = "breasts"
        return parts

    def _find_partners(self, frame: np.ndarray, parts: list[Face]) -> list[Face]:
        """One side of a chest found: look much harder for the other."""
        extra = []
        lonely = [a for a, b in pair_chests(parts) if b is None]
        for part in sorted(lonely, key=lambda p: -p.score)[:3]:
            (cx, cy), size = part.centre, max(part.w, part.h)
            side = round(max(size * 5, 48))
            box = (round(cx - side / 2), round(cy - side / 2), side)
            found = [f for mirror in (False, True) for f in self._scan(frame, box, 0.1, 320, mirror)[0]]
            for other in sorted(found, key=lambda f: -f.score):
                gap = np.hypot(other.centre[0] - cx, other.centre[1] - cy)
                small, large = sorted((size, max(other.w, other.h)))
                if other.kind in CHESTS and large < 2 * small and 0.45 * size < gap < 1.9 * size:
                    other.kind = part.kind
                    extra.append(other)
                    break
        return merge_parts(parts + extra)

    @staticmethod
    def _tiles(frame: np.ndarray) -> list[tuple[int, int, int]]:
        """Overlapping close-ups, because the model sees only small pictures."""
        height, width = frame.shape[:2]
        side = round(max(height, width) * 0.6)
        spots = lambda size: [0] if size <= side else [0, (size - side) // 2, size - side]
        return [(x, y, side) for y in spots(height) for x in spots(width)]

    def _search(self, frame: np.ndarray, scans, least: float, big: bool = True) -> list[Face]:
        parts, faces = [], []
        if big:
            whole = (0, 0, max(frame.shape[:2]))
            found = self._with_big(lambda net: self._scan(frame, whole, self.threshold, 640, whole=True, net=net))
            parts, faces = map(list, found or ([], []))
        for box, size, mirror in scans:
            more, seen = self._scan(frame, box, least, size, mirror, whole=True)
            parts += more
            faces += seen
        parts = self._find_partners(frame, merge_parts(parts))
        return sorted(self._settle(parts, faces), key=lambda p: p.x)

    def detect_photo(self, frame: np.ndarray) -> list[Face]:
        whole = (0, 0, max(frame.shape[:2]))
        scans = [(whole, 320, False), (whole, 480, True), (whole, 640, False), (whole, 640, True)]
        scans += [(tile, 320, False) for tile in self._tiles(frame)]
        parts = self._search(frame, scans, self.threshold)
        real = [self.confirm(frame, part) for part in parts]
        # One proven side of a chest is enough for both.
        for pair in pair_chests(parts):
            sides = [i for i, part in enumerate(parts) if any(part is side for side in pair)]
            if any(real[i] for i in sides):
                for i in sides:
                    real[i] = True
        return [part for part, ok in zip(parts, real) if ok]

    def set_turn(self, number: int) -> None:
        """Frames take turns with some searches. Say which turn is next."""
        self._frames = number

    def detect_video(self, frame: np.ndarray, least: float | None = None) -> list[Face]:
        """The whole frame, plus one close-up per frame, taking turns."""
        least = self.threshold if least is None else min(self.threshold, 0.15)
        tiles = self._tiles(frame)
        self._frames += 1
        scans = [((0, 0, max(frame.shape[:2])), 320 if self.light else 480, self._frames % 2 == 0)]
        if not self.light:
            scans.append((tiles[self._frames % len(tiles)], 320, False))
        # The larger model is slow, so in videos it looks at every fourth picture.
        return self._search(frame, scans, least, big=self._frames % 4 == 1)

    def confirm(self, frame: np.ndarray, part: Face) -> bool:
        """Look again from several distances. Real parts are recognised in most
        of these views, while cups, folds and reflections are only in a few."""
        big = self._ask_big_model(frame, part)
        if big is not None:
            return big
        views = [
            max(self._view(frame, part, zoom, mirror) for mirror in (False, True)) for zoom in (2, 3, 4.5, 7)
        ]
        return sum(v >= 0.1 for v in views) >= 3 and sum(sorted(views)[1:]) / 3 >= 0.9 * self.threshold

    def _view(self, frame: np.ndarray, part: Face, zoom: float, mirror: bool, net: _BigNet | None = None) -> float:
        """How sure the model is about this part, seen in a crop `zoom` times its size."""
        size = max(part.box_w, part.box_h)
        side = round(max(size * zoom, 40))
        cx, cy = part.centre
        box = (round(cx - side / 2), round(cy - side / 2), side)
        found = self._scan(frame, box, 0.05, 640 if net else 320, mirror, net=net)[0]
        return max((
            p.score for p in found if same_sort(p.kind, part.kind) and 0.4 < max(p.w, p.h) / size < 2.2
            and np.hypot(p.centre[0] - cx, p.centre[1] - cy) < 0.6 * size
        ), default=0.0)

    def _ask_big_model(self, frame: np.ndarray, part: Face) -> bool | None:
        """The larger model is surest when it sees much of what is around."""
        views = self._with_big(lambda net: [self._view(frame, part, zoom, False, net) for zoom in (7, 10)])
        return None if views is None else sum(views) / 2 >= 0.9 * self.threshold

    def _with_big(self, work):
        """Do something with the larger model. None if it is not there or not chosen."""
        if self._big_failed:
            return None
        try:
            return work(_BigNet.get(self._gpu))
        except Exception:  # a broken or different file: go on without it
            self._big_failed = True
            return None

    def look_near(self, frame: np.ndarray, part: Face, _angle: float) -> Face | None:
        side = round(max(part.box_w, part.box_h, 40) * 4)
        cx, cy = part.centre
        box = (round(cx - side / 2), round(cy - side / 2), side)
        near = [
            p for p in self._scan(frame, box, self.threshold * 0.5)[0] if same_sort(p.kind, part.kind)
            and np.hypot(p.centre[0] - cx, p.centre[1] - cy) < max(part.box_w, part.box_h) * 0.7
        ]
        best = max(near, key=lambda p: p.score, default=None)
        if best:
            best.kind = part.kind
        return best
