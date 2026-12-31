"""Finds the moments in a searched video that the user should look at.

It uses only what the search kept: where each person was, and how sure the
detector was. A warning that is wrong too often is soon ignored, so this rather
leaves out a doubtful moment than marks an ordinary one. Walking out of the
picture and the end of a scene are ordinary.
"""
from __future__ import annotations

from bisect import bisect_left
from typing import NamedTuple

import numpy as np

from .body import same_sort
from .detector import iou

RETURN = 6.0  # seconds within which someone lost may come back
LOOK = 2.0  # seconds to look at if they do not
UNSURE = 0.45  # detector scores below this, for this many seconds, need a look
UNSURE_TIME = 1.0
LONGEST = 3.0  # a look at the start of a long unsure stretch is enough
BLIND_TIME = 1.0  # seconds without any sighting while the cover goes on
JUMP = 2.5  # face sizes a cover may move between two sightings
GROW = 2.0  # times the size within a second
STEP = 0.35  # two sightings further apart than this are not neighbours


class Moment(NamedTuple):
    """Frames `first` up to, not including, `last`."""

    person: int
    first: int
    last: int
    why: str  # see `reason`
    other: int | None = None  # who this probably is afterwards, or who is in front


def reason(why: str, kind: str, covered: bool | None) -> str:
    """`covered` is None if only a part of the moment is covered."""
    thing = "face" if kind == "face" else "part"
    text = {
        "turned": f"The {thing} turned away, and the app lost it.",
        "lost": f"The app lost this {thing} while it was still in the picture.",
        "edge": f"The {thing} is at the edge of the picture, and the app lost it.",
        "drawn": "The app could not follow your box any further.",
        "blind": f"The app did not see this {thing} for a moment and guessed the place.",
        "unsure": f"The app was not sure about this {thing}.",
        "jump": "The cover makes a big jump here.",
        "grows": "The cover suddenly gets much bigger here, so it may not fit.",
        "cross": "Two people are very close here, and only one of them is covered. The app may have mixed them up.",
    }[why]
    here = {True: "It is covered here.", False: "It is not covered here.",
            None: "It is covered only part of the time here."}[covered]
    if why == "cross":
        here = {True: "This one is covered.", False: "This one is not covered.", None: "This one is partly covered."}[covered]
    return f"{text} {here}"


def _size(face) -> float:
    return float(np.sqrt(face.box_w * face.box_h))


def _distance(a, b) -> float:
    return float(np.hypot(a.centre[0] - b.centre[0], a.centre[1] - b.centre[1]))


def table(person) -> np.ndarray:
    """x, y, w, h, size and score for each frame in `person.order`, for quick sums."""
    faces = (person.faces[i] for i in person.order)
    return np.array([(f.x, f.y, f.w, f.h, _size(f), f.score) for f in faces], np.float32)


SIZE, SCORE = 4, 5


def overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`iou` for two tables, row by row."""
    wide = np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2]) - np.maximum(a[:, 0], b[:, 0])
    tall = np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3]) - np.maximum(a[:, 1], b[:, 1])
    inter = np.maximum(wide, 0) * np.maximum(tall, 0)
    return inter / (a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter)


def doubts(person, times: list[float], size: tuple[int, int]) -> list[tuple[int, int, str]]:
    """Moments where a cover is there, but may sit in the wrong place. Kept with
    the person, because it takes a while for long videos."""
    if "doubts" not in person.__dict__:
        person.__dict__["doubts"] = _find_doubts(person, times, size)
    return person.__dict__["doubts"]


def _find_doubts(person, times: list[float], size: tuple[int, int]) -> list[tuple[int, int, str]]:
    rows = person.table[person.table[:, SCORE] > 0]
    sight = np.array(person.sight)
    if len(sight) < 2:
        return []
    found = []
    when = np.array(times)[sight]
    passed = np.diff(when)
    for k in np.flatnonzero(passed > BLIND_TIME):
        a, b = int(sight[k]), int(sight[k + 1])
        if all(i in person.faces for i in range(a, b)):
            found.append((a + 1, b, "blind"))
    middle = rows[:, :2] + rows[:, 2:4] / 2
    moved = np.hypot(*np.diff(middle, axis=0).T) / np.minimum(rows[1:, SIZE], rows[:-1, SIZE])
    for k in np.flatnonzero((moved > JUMP) & (passed <= STEP)):
        found.append((max(person.first, bisect_left(times, when[k] - 0.2)), int(sight[k + 1]) + 1, "jump"))
    found += _growing(person, np.array(times)[person.order], size)
    # Stretches where every sighting is weak and none is far from the next.
    weak = rows[:, SCORE] < UNSURE
    goes_on = weak[1:] & weak[:-1] & (passed <= BLIND_TIME)
    edges = np.flatnonzero(np.diff(np.r_[False, goes_on, False]))
    for a, b in zip(edges[::2], edges[1::2]):
        if when[b] - when[a] >= UNSURE_TIME:
            until = min(int(sight[b]) + 1, bisect_left(times, when[a] + LONGEST))
            found.append((int(sight[a]), until, "unsure"))
    return found


def _growing(person, when: np.ndarray, size: tuple[int, int]) -> list[tuple[int, int, str]]:
    """Nobody comes twice as close within a second. Faces that come in at the
    edge are cut off at first, so those do not count."""
    rows, order = person.table, person.order
    later = np.minimum(np.searchsorted(when, when + 1.0), len(when) - 1)
    big = rows[later, SIZE] > GROW * rows[:, SIZE]
    room = 0.12 * rows[:, SIZE]
    inside = (rows[:, 0] > room) & (rows[:, 1] > room)
    if size[0]:
        inside &= (rows[:, 0] + rows[:, 2] < size[0] - room) & (rows[:, 1] + rows[:, 3] < size[1] - room)
    found, until = [], -1
    for k in np.flatnonzero(big & inside):
        if order[k] > until:
            until = order[later[k]]
            found.append((order[k], until + 1, "grows"))
    return found


class Finder:
    def __init__(self, people, times: list[float], cuts: list[int], size: tuple[int, int]):
        self.people, self.times, self.cuts, self.size = people, times, sorted(cuts), size

    def _scene_end(self, index: int) -> int:
        """The first frame after this scene."""
        return next((cut for cut in self.cuts if cut > index), len(self.times))

    def _scene_start(self, index: int) -> int:
        return max((cut for cut in self.cuts if cut <= index), default=0)

    def all(self) -> list[Moment]:
        found = []
        for person in self.people:
            mine = self._lost(person) + ([] if person.drawn else self._doubts(person))
            found += self._merged(mine)
        return found

    # --- covers that stop although someone may still be there ---

    def _lost(self, person) -> list[Moment]:
        found = []
        for number, (start, stop) in enumerate(person.spans):
            sight = person.sight[bisect_left(person.sight, start) : bisect_left(person.sight, stop)]
            if not sight:
                continue
            end = self._scene_end(stop - 1)
            if stop < end:
                own = person.spans[number + 1][0] if number + 1 < len(person.spans) else None
                moment = self._after(person, sight, stop, end, own)
                if moment:
                    found.append(moment)
            if person.drawn and number == 0:  # drawn because the app missed it, so look before it too
                begin = self._scene_start(start)
                early = max(begin, bisect_left(self.times, self.times[start] - LOOK))
                if early < start and not self._leaving(person, sight[::-1]) and not self._taken(person, start - 1, early):
                    found.append(Moment(person.number, early, start, "drawn"))
        return found

    def _after(self, person, sight: list[int], stop: int, end: int, own: int | None) -> Moment | None:
        times, last = self.times, sight[-1]
        if not person.drawn and (len(sight) < 5 or times[last] - times[sight[0]] < 0.4):
            return None  # too short to believe
        gone = self._leaving(person, sight)
        if gone and self._at_edge(person.faces[last]):
            return None  # walked out, whether or not they come back
        if own is not None and own < end:  # joined by the user, so it is the same person for certain
            return Moment(person.number, stop, own, self._way(person, sight))
        back = self._back(person, last, end)
        if back:
            return Moment(person.number, stop, back.first, self._way(person, sight), back.number) \
                if back.first > stop else None
        if gone:
            return None
        until = min(end, bisect_left(times, times[stop] + LOOK))
        if until <= stop or self._taken(person, stop, until - 1):
            return None
        return Moment(person.number, stop, until, self._way(person, sight))

    def _way(self, person, sight: list[int]) -> str:
        if person.drawn:
            return "drawn"
        if self._at_edge(person.faces[sight[-1]]):
            return "edge"
        if person.kind == "face":
            # Eyes move closer together, or to one side, when a head turns.
            shape = [self._profile(person.faces[i]) for i in sight[-100:]]
            if np.median(shape[-3:]) > np.median(shape) + 0.12:
                return "turned"
        return "lost"

    @staticmethod
    def _profile(face) -> float:
        """0 for a face seen from the front, larger the more it is turned."""
        left, right, nose = face.points[0], face.points[1], face.points[2]
        gap = float(np.hypot(*(right - left)))
        aside = abs(float((nose - (left + right) / 2) @ (right - left))) / max(gap, 1e-3)
        return max(0.0, 0.45 - gap / max(face.box_w, 1e-3)) * 2 + min(aside, max(face.box_w, 1.0)) / max(face.box_w, 1.0)

    def _at_edge(self, face, room: float = 0.12) -> bool:
        width, height = self.size
        margin = room * _size(face)
        return bool(width) and (face.x < margin or face.y < margin or
                                face.x + face.w > width - margin or face.y + face.h > height - margin)

    def _leaving(self, person, sight: list[int]) -> bool:
        """Were they on their way out of the picture when last seen?"""
        times, faces = self.times, person.faces
        last = sight[-1]
        face = faces[last]
        early = next((i for i in sight[-8:] if abs(times[i] - times[last]) <= 0.6), last)
        passed = abs(times[last] - times[early])
        speed = (np.array(face.centre) - faces[early].centre) / passed if passed > 0.05 else np.zeros(2)
        width, height = self.size
        if not width:
            return True  # an analysis without a picture size: nothing can be said
        if self._at_edge(face):
            # Someone who stands still at the edge is still there.
            return bool(np.hypot(*speed) > 0.25 * _size(face) or self._shrunk(person, sight))
        ahead = np.array(face.centre) + speed * 0.8
        half = _size(face) * 0.4
        return bool((ahead < half).any() or (ahead > np.array([width, height]) - half).any())

    @staticmethod
    def _shrunk(person, sight: list[int]) -> bool:
        """Is most of the face already outside the picture?"""
        usual = np.median([person.faces[i].w * person.faces[i].h for i in sight[-50:]])
        return person.faces[sight[-1]].w * person.faces[sight[-1]].h < 0.6 * usual

    def _back(self, person, last: int, end: int):
        """Someone who appears near the place soon after, alone in question."""
        face, times = person.faces[last], self.times
        options = []
        for other in self.people:
            if other is person or other.drawn != person.drawn or not same_sort(other.kind, person.kind):
                continue
            first = other.sight[0] if other.sight else other.first
            passed = times[first] - times[last]
            if first <= last or first >= end or passed > RETURN:
                continue
            seen = other.faces[first]
            small, large = sorted((_size(face), _size(seen)))
            reach = min(4.0, 1.0 + 1.2 * passed) * large
            if large < 1.8 * small and _distance(face, seen) < reach:
                options.append((_distance(face, seen) / large + passed / 4, other.number, other))
        return min(options)[2] if options else None

    @staticmethod
    def _nearest(person, index: int):
        at = bisect_left(person.order, index)
        return person.faces[min(person.order[max(0, at - 1) : at + 1], key=lambda i: abs(i - index))]

    def _taken(self, person, at: int, until: int) -> bool:
        """Is somebody else's cover on this place anyway?"""
        near = self._nearest(person, at)
        middle = (at + until) // 2
        for i in (at, middle):
            if not any(other is not person and i in other.faces and same_sort(other.kind, person.kind) and
                       (iou(near, other.faces[i]) > 0.25 or other.faces[i].contains(*near.centre))
                       for other in self.people):
                return False
        return True

    # --- covers that may sit in the wrong place ---

    def _doubts(self, person) -> list[Moment]:
        return [Moment(person.number, *doubt) for doubt in doubts(person, self.times, self.size)]

    def crossings(self, one, two) -> list[tuple[int, int]]:
        """When two people of one kind are on the same place, and then part."""
        if not same_sort(one.kind, two.kind):
            return []
        shared, mine, theirs = np.intersect1d(one.order, two.order, True, return_indices=True)
        seen = (one.table[mine, SCORE] > 0) | (two.table[theirs, SCORE] > 0)
        shared, mine, theirs = shared[seen], mine[seen], theirs[seen]
        close = shared[overlaps(one.table[mine], two.table[theirs]) > 0.3]
        # On top of each other from start to end means one face found twice.
        if not len(close) or len(close) > 0.6 * len(shared):
            return []
        breaks = np.flatnonzero(np.diff(np.array(self.times)[close]) >= 1.0)
        starts, ends = np.r_[0, breaks + 1], np.r_[breaks, len(close) - 1]
        return [(int(close[a]), int(close[b]) + 1) for a, b in zip(starts, ends)]

    def _merged(self, moments: list[Moment]) -> list[Moment]:
        """Near moments become one, with the reason that matters most."""
        rank = ("turned", "lost", "edge", "drawn", "jump", "grows", "blind", "unsure")
        result: list[Moment] = []
        for moment in sorted(moments, key=lambda m: m.first):
            if result and self.times[moment.first] - self.times[min(result[-1].last, len(self.times) - 1)] < 0.5:
                before = result[-1]
                first = min(before, moment, key=lambda m: rank.index(m.why))
                result[-1] = Moment(before.person, before.first, max(before.last, moment.last), first.why,
                                    before.other if moment.other is None else moment.other)
            else:
                result.append(moment)
        return result
