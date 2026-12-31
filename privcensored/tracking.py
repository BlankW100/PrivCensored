"""Follows each person through a video.

The whole video is searched before anything is censored. Knowing the future
lets a cover start before a face is first detected, fill the gaps where the
detector lost it, and stay steady. It also gives every person a number, so one
person can be left visible while the rest stay covered.

Matching follows the ByteTrack idea: confident detections first, then weak ones,
which may only continue a person who is already being followed.
"""
from __future__ import annotations

import os
import threading
from bisect import bisect_left, bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from pathlib import Path
from typing import Callable, NamedTuple

import cv2
import numpy as np

from .body import CHESTS, BodyDetector, same_sort
from .checks import Finder, doubts, overlaps, reason, table
from .detector import Face, FaceDetector, Nudge, iou, same_face
from .effects import Layer, _difference, face_angle, is_covered, points_reliable
from .media import Cancelled, VideoReader
from .power import slots

LOW_SCORE = 0.3  # weak detections may continue a track, never start one
MAX_GAP = 1.0  # seconds a face may be lost before it counts as gone
FOLLOW = 2.5  # the same, while the picture itself can still be followed
LEAD = 0.5  # seconds a cover starts early and stays late
CUT_LEVEL = 30  # average brightness change that counts as a new scene
DRAWN_REACH = 10.0  # seconds a hand-drawn box is followed, each way
FLOW_SIDE = 480
TINY = 1e-6  # seconds, for comparing times
# Moments examined per second. People do not move far in 1/12 of a second, so the
# frames between are filled in. 0 examines every frame.
MAX_HELPERS = 12  # threads that examine pictures ahead of the tracking, per search
AHEAD_BYTES = 100_000_000  # pictures kept in memory for them


class SearchSetup(NamedTuple):
    """Which models look at a video, and how often."""

    rate: float = 0  # moments per second, 0 for every frame
    light: bool = False
    gpu: bool = False
    large: bool = False  # the larger 18+ model checks every match


DETECTORS = {
    "Light": SearchSetup(12, light=True),
    "Standard": SearchSetup(12),
    "Thorough": SearchSetup(0),
}


@dataclass
class Person:
    """Never changed in place, only replaced, so earlier states stay valid."""

    number: int
    faces: dict[int, Face]  # frame index -> face
    thumb: np.ndarray | None = None  # BGR
    drawn: bool = False
    whole: tuple["Person", ...] = ()  # joined by the user: the people this was made of

    @property
    def kind(self) -> str:
        return next(iter(self.faces.values())).kind

    @cached_property
    def order(self) -> list[int]:
        return sorted(self.faces)

    @cached_property
    def sight(self) -> list[int]:
        """The frames where they were really found."""
        return [i for i in self.order if self.faces[i].score > 0]

    @cached_property
    def spans(self) -> list[tuple[int, int]]:
        """Stretches of frames with a known place: first, and the one after the last."""
        order = self.order
        starts = [k for k in range(len(order)) if not k or order[k] != order[k - 1] + 1]
        return [(order[a], order[b - 1] + 1) for a, b in zip(starts, [*starts[1:], len(order)])]

    @cached_property
    def table(self) -> np.ndarray:
        return table(self)

    def __getstate__(self):
        """Without what is only kept for speed."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @property
    def seen(self) -> tuple[int, int]:
        """First and last frame where they were really found.

        Covers start a little earlier and end later, see `first` and `last`.
        """
        found = self.sight or self.order
        return found[0], found[-1]

    @cached_property
    def best(self) -> int:
        """The frame where this person is seen most clearly."""
        return max(self.faces, key=lambda i: self.faces[i].score)

    @property
    def first(self) -> int:
        return self.order[0]

    @property
    def last(self) -> int:
        return self.order[-1]


class Part(NamedTuple):
    """A stretch of a person's lane, in seconds."""

    start: float
    end: float
    state: str  # "covered", "visible" or "check"


class Check(NamedTuple):
    """A moment where the app is not sure, in seconds."""

    person: int
    start: float
    end: float
    reason: str
    done: bool
    covered: bool | None  # None if only for a part of it
    other: int | None = None  # probably the same person, or the one who is too close


class Choices(NamedTuple):
    """Everything the user can change, without pictures of what was found.

    Holds only references to things that are never changed in place, so keeping
    many of these for undo costs next to nothing.
    """

    visible: frozenset[int]
    forced: frozenset[int]
    adjust: dict
    parts: dict
    checked: dict
    joined: tuple[tuple[int, ...], ...]
    drawn: tuple[Person, ...] | None  # None to leave the drawn ones as they are


Marks = tuple[tuple[float, float, bool], ...]  # start, end, covered: sorted, no overlap


def _marked(marks: Marks, time: float) -> bool | None:
    """What the user chose for this moment only, if anything."""
    at = bisect_right(marks, (time + TINY, float("inf"))) - 1
    return marks[at][2] if at >= 0 and time < marks[at][1] - TINY else None


def _with_mark(marks: Marks, start: float, end: float, covered: bool) -> Marks:
    """Put one more on top, and merge what touches."""
    rest = []
    for a, b, state in marks:
        rest += [(x, y, state) for x, y in ((a, min(b, start)), (max(a, end), b)) if y - x > TINY]
    result: list[tuple[float, float, bool]] = []
    for a, b, state in sorted([*rest, (start, end, covered)]):
        if result and result[-1][2] == state and a - result[-1][1] < TINY:
            result[-1] = result[-1][0], b, state
        else:
            result.append((a, b, state))
    return tuple(result)


def _nudge_at(keys: dict[int, Nudge], index: int) -> Nudge:
    """Between two changed frames the cover glides from one to the other."""
    frames = sorted(keys)
    at = bisect_left(frames, index)
    if at == 0 or at == len(frames):
        return keys[frames[min(at, len(frames) - 1)]]
    before, after = frames[at - 1], frames[at]
    share = (index - before) / (after - before)
    return Nudge(*(a + (b - a) * share for a, b in zip(keys[before], keys[after])))


@dataclass
class Analysis:
    """Every person in a video, and which of them stay visible.

    `faces_at` is the single truth for the preview, the player and the export.
    """

    times: list[float]
    people: list[Person]
    cuts: list[int] = field(default_factory=list)
    visible: frozenset[int] = frozenset()  # numbers of people left uncovered
    forced: frozenset[int] = frozenset()  # covered by hand, see Face.forced
    # Hand-made changes: person -> region -> frame index -> Nudge. Between two
    # changed frames the cover glides from one to the other.
    adjust: dict[int, dict[str, dict[int, Nudge]]] = field(default_factory=dict)
    searched: frozenset[str] = frozenset()  # "face", "body" or both
    size: tuple[int, int] = (0, 0)  # of the picture, 0 if not known
    # What counts for a part of the video only: person -> marks. The rest of a
    # person follows `visible`.
    parts: dict[int, Marks] = field(default_factory=dict)
    checked: dict[int, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    top: int = 0  # the highest number ever given, so none is used twice
    # After a new search: earlier number -> number now, for the kind that was
    # added last. Whoever is not in it was not found again.
    renumbered: dict[int, int] = field(default_factory=dict)

    def __getstate__(self):
        """Without the results kept for speed. They also hold people, and with
        them pictures, which must never get into a recovery file."""
        return {name: value for name, value in self.__dict__.items() if not name.startswith("_")}

    # --- where everyone is ---

    def index_at(self, time: float) -> int:
        i = bisect_left(self.times, time)
        if i >= len(self.times):
            return len(self.times) - 1
        if i and time - self.times[i - 1] <= self.times[i] - time:
            return i - 1
        return i

    def faces_at(self, time: float) -> list[Face]:
        i = self.index_at(time)
        visible, forced, parts, adjust = self.visible, self.forced, self.parts, self.adjust
        result = []
        for person in self.people:
            number, face = person.number, person.faces.get(i)
            mark = _marked(parts[number], self.times[i]) if number in parts else None
            if face is None:
                if not mark:
                    continue
                face = self._between(person, i)
            nudges = {region: _nudge_at(keys, i) for region, keys in adjust[number].items()} if number in adjust else {}
            result.append(replace(
                face, person=number, enabled=number not in visible if mark is None else mark,
                forced=number in forced or mark is True, adjust=nudges,
            ))
        return result

    def _between(self, person: Person, index: int) -> Face:
        """Where a cover goes that the user wants although nobody was found."""
        order = person.order
        at = bisect_left(order, index)
        near = order[max(0, at - 1) : at + 1]
        start, end = self.scene(index)
        # A place from before a cut says nothing about the time after it.
        near = [i for i in near if start <= i <= end] or near
        if len(near) == 1 or not start <= near[0] <= near[1] <= end:
            return replace(person.faces[min(near, key=lambda i: abs(i - index))], score=0.0)
        a, b = (person.faces[i] for i in near)
        when = [self.times[i] for i in (near[0], index, near[1])]
        share = (when[1] - when[0]) / max(when[2] - when[0], TINY)
        angle = face_angle(a)
        turn = angle + _difference(face_angle(b), angle) * share
        face = _from_numbers(_numbers(a) + (_numbers(b) - _numbers(a)) * share, turn, 0.0, a.kind)
        return replace(face, manual=a.manual, unsure=a.unsure or b.unsure)

    def scene(self, index: int) -> tuple[int, int]:
        """First and last frame of the scene that holds this frame."""
        start = max((c for c in self.cuts if c <= index), default=0)
        end = min((c for c in self.cuts if c > index), default=len(self.times)) - 1
        return start, end

    def person(self, number: int) -> Person | None:
        return next((p for p in self.people if p.number == number), None)

    # --- covering whole people, or a part of the video ---

    def cover(self, number: int, covered: bool, forced: bool = False) -> None:
        """The switch for a whole person. It takes back what was chosen for parts.

        Turning it on never uncovers anything, so covers that were added by hand
        where nobody was found stay. Turning it off removes them.
        """
        person = self.person(number)
        self.visible = self.visible - {number} if covered else self.visible | {number}
        self.forced = self.forced | {number} if forced else self.forced - {number}
        kept: Marks = ()
        if covered and person:
            for a, b, state in self._stretches(person):
                if _marked(self.parts.get(number, ()), self.times[a]) and state is None:
                    kept = _with_mark(kept, self._edge(a), self._edge(b), True)
        self._set_marks(number, kept)

    def set_part(self, person: int, start: float, end: float, covered: bool) -> None:
        """Cover someone, or leave them visible, only from `start` to `end`.

        Whole frames count. One that is only partly inside is covered.
        """
        if not self.person(person):
            return
        start, end = sorted((start, end))
        if covered:
            a, b = bisect_right(self.times, start + TINY) - 1, bisect_left(self.times, end - TINY)
        else:
            a, b = bisect_left(self.times, start - TINY), bisect_right(self.times, end + TINY) - 1
            if end >= self._edge(len(self.times)) - TINY:
                b = len(self.times)
        self._mark(person, max(0, a), b, covered)

    def _mark(self, person: int, first: int, last: int, covered: bool) -> None:
        if last > first:
            marks = _with_mark(self.parts.get(person, ()), self._edge(first), self._edge(last), covered)
            self._set_marks(person, marks)

    def _set_marks(self, person: int, marks: Marks) -> None:
        # Never edited in place, so earlier states stay valid for undo.
        parts = {n: value for n, value in self.parts.items() if n != person}
        self.parts = {**parts, person: marks} if marks else parts

    def move_end(self, person: int, part_start: float, side: str, time: float) -> float | None:
        """Make the cover that starts at `part_start` longer or shorter. Returns
        where its "start" or "end" is now. At least one frame stays covered."""
        covered = [part for part in self.lane(person) if part.state == "covered"]
        if not covered:
            return None
        part = min(covered, key=lambda p: (not p.start - TINY <= part_start < p.end - TINY, abs(p.start - part_start)))
        first, last = (bisect_left(self.times, t - TINY) for t in part[:2])
        time = min(max(time, 0.0), self._edge(len(self.times)))
        if side == "end":
            at = max(first + 1, bisect_left(self.times, time - TINY))
            self._mark(person, *((last, at, True) if at > last else (at, last, False)))
        else:
            at = max(0, min(last - 1, bisect_right(self.times, time + TINY) - 1))
            self._mark(person, *((at, first, True) if at < first else (first, at, False)))
        return self._edge(at)

    def _edge(self, index: int) -> float:
        """When a frame starts. Also works for the one after the last."""
        times = self.times
        if index < len(times):
            return times[index]
        return times[-1] + ((times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.04)

    def _stretches(self, person: Person, more=()) -> list[tuple[int, int, Face | None]]:
        """The video cut up so that the state never changes inside a piece.
        Each has an example of the face, or None where nobody was found."""
        edges = {0, len(self.times), *more}
        for a, b, _ in self.parts.get(person.number, ()):
            edges |= {bisect_left(self.times, a - TINY), bisect_left(self.times, b - TINY)}
        spans = person.spans
        if person.whole:  # drawn and found frames may follow each other
            spans = spans + [span for one in person.whole for span in one.spans]
        for a, b in spans:
            edges |= {a, b}
        order = sorted(edge for edge in edges if 0 <= edge <= len(self.times))
        return [(a, b, person.faces.get(a)) for a, b in zip(order, order[1:])]

    def _covered(self, person: Person, index: int, face: Face | None, layers: list[Layer] | None) -> bool | None:
        """None where there is neither a face nor a cover."""
        number = person.number
        mark = _marked(self.parts.get(number, ()), self.times[index])
        if face is None and not mark:
            return None
        if not (number not in self.visible if mark is None else mark):
            return False
        if layers is None:
            return True
        face = face or person.faces[person.order[0]]
        return is_covered(replace(face, person=number, enabled=True, forced=number in self.forced or bool(mark)), layers)

    def lane(self, person: int, layers: list[Layer] | None = None, checks: list[Check] | None = None) -> list[Part]:
        """What happens with this person over time. Without `layers`, the look is
        taken to cover everything. `checks` are those to mark in it, all if None."""
        found = self.person(person)
        if not found:
            return []
        checks = [
            tuple(bisect_left(self.times, t - TINY) for t in (check.start, check.end))
            for check in (self.checks(layers) if checks is None else checks) if check.person == person and not check.done
        ]
        result: list[Part] = []
        for a, b, face in self._stretches(found, [edge for check in checks for edge in check]):
            state = {True: "covered", False: "visible", None: None}[self._covered(found, a, face, layers)]
            if any(first <= a < last for first, last in checks):
                state = "check"
            if state is None:
                continue
            start, end = self._edge(a), self._edge(b)
            if result and result[-1].state == state and result[-1].end == start:
                start = result.pop().start
            result.append(Part(start, end, state))
        return result

    # --- moments to look at ---

    def checks(self, layers: list[Layer] | None = None) -> list[Check]:
        """The moments where the app is not sure, in order. People who are left
        visible, or whom the look leaves out, need none."""
        kept = self.__dict__.get("_moments")
        if not kept or kept[0] is not self.people:
            finder = Finder(self.people, self.times, self.cuts, self.size)
            kept = self._moments = (self.people, finder, finder.all(), {})
        _, finder, moments, pairs = kept
        people = {p.number: p for p in self.people}
        result = []
        for moment in moments:
            person = people[moment.person]
            face = person.faces[person.best]
            if person.number in self.visible or (person.kind == "male_chest" and person.number not in self.forced):
                continue
            if layers is not None and not is_covered(
                replace(face, person=person.number, enabled=True, forced=person.number in self.forced), layers
            ):
                continue
            result.append(self._check(person, moment.first, moment.last, moment.why, moment.other))
        # Mixing two people up matters only if one of them stays visible.
        for number in self.visible & people.keys():
            shown = people[number]
            for other in self.people:
                if other.number in self.visible or other.first > shown.last or shown.first > other.last:
                    continue
                pair = number, other.number
                if pair not in pairs:
                    pairs[pair] = finder.crossings(shown, other)
                result += [self._check(shown, a, b, "cross", other.number) for a, b in pairs[pair]]
        return sorted(result, key=lambda check: (check.start, check.person))

    def _check(self, person: Person, first: int, last: int, why: str, other: int | None) -> Check:
        states, decided = set(), 0.0
        for a, b, face in self._stretches(person, (first, last)):
            if first <= a < last:
                states.add(bool(self._covered(person, a, face, None)))
                if _marked(self.parts.get(person.number, ()), self.times[a]) is not None:
                    decided += self._edge(b) - self._edge(a)
        start, end = self._edge(first), self._edge(last)
        # What the user chose for this very moment needs no second look.
        done = decided > 0.9 * (end - start) or any(
            min(b, end) - max(a, start) > 0.6 * (end - start) for a, b in self.checked.get(person.number, ())
        )
        covered = states.pop() if len(states) == 1 else None
        return Check(person.number, start, end, reason(why, person.kind, covered), done, covered, other)

    def mark_checked(self, person: int, start: float, done: bool = True) -> None:
        """The user looked at the check that starts here."""
        mine = [check for check in self.checks() if check.person == person]
        if not mine:
            return
        check = min(mine, key=lambda c: abs(c.start - start))
        kept = tuple((a, b) for a, b in self.checked.get(person, ()) if b <= check.start or a >= check.end)
        if done:
            kept += ((check.start, check.end),)
        rest = {n: value for n, value in self.checked.items() if n != person}
        self.checked = {**rest, person: kept} if kept else rest

    # --- moving covers ---

    def set_nudge(self, number: int, region: str, time: float, nudge: Nudge) -> None:
        """Change a cover. The first change counts for the whole video."""
        # Never edited in place, so earlier states stay valid for undo.
        regions = self.adjust.get(number, {})
        keys = {**regions.get(region, {}), self.index_at(time): nudge}
        self.adjust = {**self.adjust, number: {**regions, region: keys}}

    def clear_nudges(self, number: int) -> None:
        self.adjust = {n: regions for n, regions in self.adjust.items() if n != number}

    def keys(self, person: int) -> list[float]:
        """The moments where the user moved the cover."""
        return [self.times[i] for i in sorted({i for keys in self.adjust.get(person, {}).values() for i in keys})]

    def remove_key(self, person: int, time: float) -> None:
        index = self.index_at(time)
        regions = {
            region: {i: nudge for i, nudge in keys.items() if i != index}
            for region, keys in self.adjust.get(person, {}).items()
        }
        self.clear_nudges(person)
        if any(regions.values()):
            self.adjust = {**self.adjust, person: {region: keys for region, keys in regions.items() if keys}}

    # --- undo and recovery ---

    def state(self) -> Choices:
        """What the user can change, for undo."""
        base = self._originals()
        return Choices(
            self.visible, self.forced, self.adjust, self.parts, self.checked,
            tuple(tuple(one.number for one in p.whole) for p in self.people if p.whole),
            tuple(p for p in base if p.drawn),
        )

    def restore(self, state: Choices) -> None:
        base = self._originals()
        if state.drawn is not None:
            base = [p for p in base if not p.drawn] + list(state.drawn)
        same = {tuple(one.number for one in p.whole): p for p in self.people if p.whole}
        known = {p.number: p for p in base}
        for numbers in state.joined:
            if all(n in known for n in numbers):
                whole = same.get(numbers) or self._made_of([known[n] for n in numbers])
                base = [p for p in base if p.number not in numbers] + [whole]
        self.people = sorted(base, key=lambda p: p.number)
        self.visible, self.forced, self.adjust = state.visible, state.forced, state.adjust
        self.parts, self.checked = state.parts, state.checked

    def _originals(self) -> list[Person]:
        return [one for p in self.people for one in p.whole or (p,)]

    # --- adding, removing and joining people ---

    @property
    def highest(self) -> int:
        return max(self.top, max((p.number for p in self._originals()), default=0))

    def add_drawn(self, faces: dict[int, Face], thumb) -> Person:
        self.top = self.highest + 1
        person = Person(self.top, faces, thumb, drawn=True)
        self.people = self.people + [person]
        return person

    def remove(self, number: int) -> None:
        self.top = self.highest
        self.people = [p for p in self.people if p.number != number]
        self.visible, self.forced = self.visible - {number}, self.forced - {number}
        self.clear_nudges(number)
        self._set_marks(number, ())
        self.checked = {n: value for n, value in self.checked.items() if n != number}

    def can_join(self, a: int, b: int) -> bool:
        """Not if both were seen at the same moment."""
        one, two = self.person(a), self.person(b)
        return bool(one and two) and one is not two and same_sort(one.kind, two.kind) and not self._both_seen(one, two)

    def join_people(self, a: int, b: int) -> bool:
        """The user says these are the same person. The lower number stays.

        False if that cannot be, because both were seen at the same moment. No
        cover moves or disappears by this: where the two had different choices,
        each keeps its own as a part.
        """
        one, two = self.person(min(a, b)), self.person(max(a, b))
        if not self.can_join(a, b):
            return False
        whole = self._made_of([*(one.whole or (one,)), *(two.whole or (two,))])
        keep, gone = one.number, two.number
        visible = one.number in self.visible and two.number in self.visible
        edges = {edge for p in (one, two) for piece in self._stretches(p) for edge in piece[:2]}
        order, marks = sorted(edges), ()
        for first, last in zip(order, order[1:]):
            time = self.times[first]
            states = [self._covered(p, first, p.faces.get(first), None) for p in (one, two)]
            chosen = [_marked(self.parts.get(p.number, ()), time) for p in (one, two)]
            covered = True if True in states else False if False in states or False in chosen else None
            if covered is None or (chosen == [None, None] and covered != visible):
                continue
            marks = _with_mark(marks, self._edge(first), self._edge(last), covered)
        adjust = self._joined_nudges(one, two, whole)
        checked = self.checked.get(keep, ()) + self.checked.get(gone, ())

        self.people = [whole if p is one else p for p in self.people if p is not two]
        self.visible = self.visible - {keep, gone} | ({keep} if visible else set())
        self.forced = self.forced - {gone} | ({keep} if gone in self.forced else set())
        self.clear_nudges(gone)
        self.clear_nudges(keep)
        if adjust:
            self.adjust = {**self.adjust, keep: adjust}
        self._set_marks(gone, ())
        self._set_marks(keep, marks)
        rest = {n: value for n, value in self.checked.items() if n not in (keep, gone)}
        self.checked = {**rest, keep: checked} if checked else rest
        return True

    def _both_seen(self, one: Person, two: Person) -> bool:
        """Not every frame is examined, so look at the time around each sighting."""
        def runs(person: Person):
            result: list[list[int]] = []
            for i in person.sight:
                if result and self.times[i] - self.times[result[-1][1]] <= 0.35:
                    result[-1][1] = i
                else:
                    result.append([i, i])
            return result

        mine, theirs = runs(one), runs(two)
        i = j = 0
        while i < len(mine) and j < len(theirs):
            if mine[i][0] <= theirs[j][1] and theirs[j][0] <= mine[i][1]:
                return True
            if mine[i][1] < theirs[j][1]:
                i += 1
            else:
                j += 1
        return False

    @staticmethod
    def _nearer(one: Person, two: Person, index: int) -> Person:
        """Which of the two was really seen closer to this frame?"""
        def away(person: Person) -> int:
            sight = person.sight or person.order
            at = bisect_left(sight, index)
            return min(abs(i - index) for i in sight[max(0, at - 1) : at + 1])

        return one if away(one) <= away(two) else two

    def _made_of(self, people: list[Person]) -> Person:
        """One person out of several, without asking whether that can be."""
        faces = dict(people[0].faces)
        so_far = people[0]
        for other in people[1:]:
            for i, face in other.faces.items():
                mine = faces.get(i)
                if mine is None or (face.score > 0 >= mine.score):
                    faces[i] = face
                elif mine.score <= 0 and iou(mine, face) > 0.5:
                    faces[i] = mine if self._nearer(so_far, other, i) is so_far else face
                elif mine.score <= 0:
                    # Two guesses that disagree: cover both places.
                    x, y = min(mine.x, face.x), min(mine.y, face.y)
                    right, low = max(mine.x + mine.w, face.x + face.w), max(mine.y + mine.h, face.y + face.h)
                    faces[i] = replace(Face.from_box(x, y, right - x, low - y), score=0.0, unsure=True,
                                       kind=face.kind, manual=mine.manual or face.manual)
            so_far = Person(0, faces)
            faces = dict(faces)
        if len({face.kind for face in faces.values()}) > 1:  # mixed up chests: the one that gets covered
            faces = {i: replace(face, kind="breasts") for i, face in faces.items()}
        best = max(people, key=lambda p: p.faces[p.best].score)
        return Person(min(p.number for p in people), faces, best.thumb, all(p.drawn for p in people), tuple(people))

    def _joined_nudges(self, one: Person, two: Person, whole: Person) -> dict[str, dict[int, Nudge]]:
        """The changes of both. Where one person's frames end and the other's
        begin, both sides are held, so no change glides into the other's covers."""
        mine, theirs = self.adjust.get(one.number, {}), self.adjust.get(two.number, {})
        if not mine and not theirs:
            return {}
        owner = {
            i: one if i not in two.faces else two if i not in one.faces else self._nearer(one, two, i)
            for i in whole.order
        }
        turns = [(i, j) for i, j in zip(whole.order, whole.order[1:]) if owner[i] is not owner[j]]
        result = {}
        for region in mine.keys() | theirs.keys():
            of = {id(p): changes.get(region, {}) for p, changes in ((one, mine), (two, theirs))}
            keys = {i: nudge for p in (two, one) for i, nudge in of[id(p)].items() if owner.get(i, p) is p}
            for pair in turns:
                for i in pair:
                    own = of[id(owner[i])]
                    keys[i] = _nudge_at(own, i) if own else Nudge()
            result[region] = keys
        return result

    # --- a new search ---

    def adopt(self, old: "Analysis") -> None:
        """Carry the user's choices over from an earlier search of this video.
        `renumbered` tells afterwards who is who."""
        self.renumbered = {}
        for person in old.people:
            found = []
            for one in person.whole or (person,):
                match = self.add_drawn(one.faces, one.thumb) if one.drawn else self._same_person(one)
                if match and match.number not in found:
                    found.append(match.number)
            if not found:
                self._keep_covers(old, person)
                continue
            number, apart = found[0], []
            for other in found[1:]:
                if self.join_people(number, other):
                    number = min(number, other)
                else:
                    apart.append(other)
            self.renumbered[person.number] = number
            for match in (number, *apart):
                if person.number in old.visible:
                    self.visible = self.visible | {match}
                if person.number in old.forced:
                    self.forced = self.forced | {match}
                if person.number in old.adjust:
                    self.adjust = {**self.adjust, match: old.adjust[person.number]}
                if person.number in old.parts:
                    self.parts = {**self.parts, match: old.parts[person.number]}
                if person.number in old.checked:
                    self.checked = {**self.checked, match: old.checked[person.number]}

    def _keep_covers(self, old: "Analysis", person: Person) -> None:
        """Not found again. What was covered by hand where nobody was found must
        stay covered, so it becomes a drawn cover."""
        faces = {
            i: replace(old._between(person, i), manual=True)
            for a, b, face in old._stretches(person) if face is None
            and _marked(old.parts.get(person.number, ()), old.times[a])
            for i in range(a, b) if i < len(self.times)
        }
        if faces:
            number = self.renumbered[person.number] = self.add_drawn(faces, person.thumb).number
            if person.number in old.adjust:
                self.adjust = {**self.adjust, number: old.adjust[person.number]}

    def _same_person(self, person: Person) -> Person | None:
        """Only when it is clearly the same person all the way through."""
        for new in self.people:
            if new.kind != person.kind or new.first > person.last or person.first > new.last:
                continue
            middle = (max(new.first, person.first) + min(new.last, person.last)) // 2
            if middle in new.faces and middle in person.faces and iou(new.faces[middle], person.faces[middle]) <= 0.3:
                continue
            shared, mine, theirs = np.intersect1d(person.order, new.order, True, return_indices=True)
            if len(shared) < 0.7 * max(len(person.faces), len(new.faces)):
                continue
            if (overlaps(person.table[mine], new.table[theirs]) > 0.3).all():
                return new
        return None


# --- Following faces ---------------------------------------------------------


def _shifted(face: Face, dx: float, dy: float) -> Face:
    return replace(face, x=face.x + dx, y=face.y + dy, points=face.points + np.float32([dx, dy]))


def _likeness(a: Face, b: Face) -> float:
    """0 to 1: how likely two boxes are the same face one moment apart."""
    if not same_sort(a.kind, b.kind):
        return 0.0
    overlap = iou(a, b)
    if overlap > 0.1:
        return overlap
    small, large = sorted((max(a.box_w, a.box_h), max(b.box_w, b.box_h)))
    (ax, ay), (bx, by) = a.centre, b.centre
    distance = np.hypot(ax - bx, ay - by) / small
    return 0.1 * (1 - distance / 0.7) if distance < 0.7 and large < small * 1.6 else 0.0


def make_thumb(frame: np.ndarray, face: Face) -> np.ndarray | None:
    """A small picture of a face for the list. 18+ parts are pixelated."""
    side = max(face.w, face.h) * 0.75
    cx, cy = face.centre
    crop = frame[max(0, int(cy - side)) : int(cy + side) + 1, max(0, int(cx - side)) : int(cx + side) + 1]
    if not crop.size:
        return None
    if face.kind != "face":
        crop = cv2.resize(crop, (6, 6), interpolation=cv2.INTER_AREA)
        return cv2.resize(crop, (96, 96), interpolation=cv2.INTER_NEAREST)
    scale = 96 / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _size(face: Face) -> float:
    return float(np.sqrt(face.box_w * face.box_h))


def _steady(faces: dict[int, Face]) -> dict[int, Face]:
    """Drop sightings that are suddenly far too big or small.

    Nobody doubles in size from one moment to the next, but one bad match can
    otherwise blow a cover up to fill the screen.
    """
    order = sorted(faces)
    sizes = np.array([_size(faces[i]) for i in order])
    if len(order) < 3:
        # Too few to tell which is wrong. Keep the one the detector trusts most.
        if len(order) == 2 and max(sizes) > 1.6 * min(sizes):
            best = max(order, key=lambda i: faces[i].score)
            return {best: faces[best]}
        return faces
    kept = {}
    for k, i in enumerate(order):
        around = np.median(sizes[max(0, k - 5) : k + 6])
        if around / 1.6 < sizes[k] < around * 1.6:
            kept[i] = faces[i]
    return _without_slips(kept or faces)


def _without_slips(faces: dict[int, Face]) -> dict[int, Face]:
    """Drop sightings whose tilt or eyes disagree with those around them."""
    order = [i for i in sorted(faces) if points_reliable(faces[i])]
    if len(order) < 5 or faces[order[0]].kind != "face":
        return faces
    tilt = np.unwrap([face_angle(faces[i]) for i in order])
    # Where the eyes are, seen from the middle of the face, in face sizes.
    eyes = np.array([(faces[i].points[:2].mean(0) - faces[i].centre) / _size(faces[i]) for i in order])
    result = dict(faces)
    for k, i in enumerate(order):
        window = slice(max(0, k - 2), k + 3)
        turned = abs(tilt[k] - np.median(tilt[window]))
        moved = np.hypot(*(eyes[k] - np.median(eyes[window], 0)))
        if turned > np.radians(14) or moved > 0.14:
            del result[i]
    return result


def _borrow_points(faces: dict[int, Face]) -> dict[int, Face]:
    """Give frames with unclear eyes the layout from the nearest clear frame.

    Without this, an eye bar would jump to a whole-face cover for those frames.
    """
    clear = [i for i, face in faces.items() if face.kind == "face" and points_reliable(face)]
    if len(clear) < max(1, 0.1 * len(faces)):
        return faces
    clear.sort()
    result = {}
    for i, face in faces.items():
        if face.kind == "face" and not points_reliable(face):
            at = bisect_left(clear, i)
            near = min(clear[max(0, at - 1) : at + 1], key=lambda c: abs(c - i))
            model = faces[near].scaled(_size(face) / _size(faces[near]))
            dx, dy = np.array(face.centre) - model.centre
            face = replace(_shifted(model, dx, dy), score=face.score)
        result[i] = face
    return result


class _Track:
    def __init__(self, index: int, time: float, face: Face):
        self.faces = {index: face}
        self.last_time = time
        self.speed = np.zeros(2)  # pixels per second
        self.turning = 0.0  # degrees per second
        self.thumb, self.thumb_value = None, 0.0
        self.followed: dict[int, Face] = {}  # places taken from the picture's movement
        self.size = _size(face)  # at the last real sighting
        self.checked = self.confirmed = 0  # how often a second opinion was asked and given

    @property
    def last_face(self) -> Face:
        return self.faces[max(self.faces)]

    @property
    def hurried(self) -> bool:
        if self.followed and max(self.followed) > max(self.faces):
            return True
        return np.hypot(*self.speed) > 1.2 * self.size or self.turning > 60

    def expected(self, time: float) -> Face:
        if self.followed and max(self.followed) > max(self.faces):
            return self.followed[max(self.followed)]
        # Do not trust an old speed for long.
        ahead = min(time - self.last_time, 0.25)
        return _shifted(self.last_face, *(self.speed * ahead))

    def add(self, index: int, time: float, face: Face) -> None:
        step = max(time - self.last_time, 1e-3)
        moved = (np.array(face.centre) - self.last_face.centre) / step
        self.speed = 0.6 * self.speed + 0.4 * moved
        turned = abs(np.degrees(_difference(face_angle(face), face_angle(self.last_face)))) / step
        self.turning = 0.6 * self.turning + 0.4 * min(turned, 360)
        self.faces[index], self.last_time, self.size = face, time, _size(face)


def _match(tracks: list[_Track], faces: list[Face], time: float, least: float):
    """Pair tracks with faces, best pairs first."""
    pairs = sorted(
        ((_likeness(t.expected(time), f), ti, fi) for ti, t in enumerate(tracks) for fi, f in enumerate(faces)),
        reverse=True,
    )
    used_t, used_f, result = set(), set(), []
    for value, ti, fi in pairs:
        if value <= least:
            break
        if ti not in used_t and fi not in used_f:
            used_t.add(ti)
            used_f.add(fi)
            result.append((tracks[ti], faces[fi]))
    return (
        result,
        [t for i, t in enumerate(tracks) if i not in used_t],
        [f for i, f in enumerate(faces) if i not in used_f],
    )


class Tracker:
    def __init__(self, detector: FaceDetector | BodyDetector):
        self.detector = detector
        self.low = min(LOW_SCORE, detector.threshold * 0.6)
        self.active: list[_Track] = []
        self.done: list[_Track] = []
        self.times: list[float] = []
        self.steps: list[int] = []  # the frames that were examined
        self.weak: dict[int, list[Face]] = {}  # their unused weak detections
        self.cuts: list[int] = []
        self._tiny = None
        self._grays: deque[tuple[int, float, np.ndarray]] = deque()  # the last few seconds
        self._scale = 1.0
        self._short = 1  # short side of the picture
        self._picture = (0, 0)  # width and height

    def new_scene(self, tiny: np.ndarray) -> bool:
        """Compare with the frame before. Call this once for every frame."""
        before, self._tiny = self._tiny, tiny
        return before is not None and cv2.absdiff(tiny, before).mean() > CUT_LEVEL

    def due(self, time: float, rate: float) -> bool:
        """Is it time to examine a frame again?"""
        if not rate or not self.steps:
            return True
        return time - self.times[self.steps[-1]] >= 0.999 / self.wanted_rate(rate)

    def wanted_rate(self, rate: float) -> float:
        """Twice as often when someone moves or tilts fast, or was just lost."""
        return rate * 2 if any(track.hurried for track in self.active) else rate

    def skip_frame(self, time: float) -> None:
        self.times.append(time)

    def add_frame(self, time: float, frame: np.ndarray, cut: bool | None = None, found: list[Face] | None = None) -> None:
        """`found` is what the detector saw, if it was asked already."""
        index = len(self.times)
        self.times.append(time)
        if cut is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cut = self.new_scene(cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA))
        before = self.steps[-1] if self.steps else -1
        self.steps.append(index)
        if cut:
            self.cuts.append(index)
            self.done += self.active
            self.active = []
            self._grays.clear()
        self._short = min(frame.shape[:2])
        self._picture = frame.shape[1], frame.shape[0]
        self._scale = min(1.0, FLOW_SIDE / max(frame.shape[:2]))
        gray = cv2.resize(frame, None, fx=self._scale, fy=self._scale, interpolation=cv2.INTER_AREA)
        self._grays.append((index, time, cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)))
        while time - self._grays[0][1] > FOLLOW:
            self._grays.popleft()

        if found is None:
            found = self.detector.detect_video(frame, self.low)
        strong = [f for f in found if f.score >= self.detector.threshold]
        weak = [f for f in found if f.score < self.detector.threshold]
        pairs, lost, new = _match(self.active, strong, time, 0.0)
        more, lost, weak = _match(lost, weak, time, 0.25)
        pairs += more
        for track in sorted(lost, key=lambda t: -t.last_time)[:6]:
            face = self.detector.look_near(frame, track.expected(time), face_angle(track.last_face))
            if face and not any(same_face(face, other) for _, other in pairs):
                pairs.append((track, face))
                new = [f for f in new if not same_face(f, face)]
        pairs = self._straighten(frame, pairs)
        for track, face in pairs:
            track.add(index, time, face)
            self._second_opinion(track, frame, face)
            self._keep_thumb(track, frame, face)
        matched = {id(track) for track, _ in pairs}
        for track in self.active:
            if id(track) not in matched:
                self._follow(track, before, index)
        for face in new:
            if not any(same_face(face, other) for _, other in pairs):
                track = _Track(index, time, face)
                self._second_opinion(track, frame, face)
                self._keep_thumb(track, frame, face)
                self._follow_back(track, index)
                self.active.append(track)
        self.weak[index] = weak
        gone = [
            t for t in self.active
            if time - t.last_time > (FOLLOW if index in t.followed else MAX_GAP)
        ]
        self.done += gone
        self.active = [t for t in self.active if t not in gone]

    def _second_opinion(self, track: _Track, frame: np.ndarray, face: Face) -> None:
        """Ask the other model now and then whether this is a face at all."""
        count = len(track.faces)
        if face.second >= 0.5:
            track.checked += 1
            track.confirmed += 1
        elif count <= 3 or (count in (6, 12, 25, 50, 100, 200) and not (face.kind != "face" and track.confirmed > 2)):
            track.checked += 1
            track.confirmed += self.detector.confirm(frame, face)

    def _moved(self, face: Face, size: float, old: np.ndarray, new: np.ndarray) -> Face | None:
        """The same face one frame on, judged by how the picture moved."""
        k = self._scale
        cx, cy = face.centre
        box = _flow_step(old, new, np.array([cx * k, cy * k, face.w * k, face.h * k]))
        if box is None:
            return None
        # Small errors add up over many frames, so the size may only drift a little.
        grow = float(np.clip(box[2] / (face.w * k), size / 1.25 / _size(face), size * 1.25 / _size(face)))
        result = face.scaled(grow)
        rx, ry = result.centre
        return replace(_shifted(result, box[0] / k - rx, box[1] / k - ry), score=0.0)

    def _follow(self, track: _Track, before: int, index: int) -> None:
        """Detection lost this face. Keep the cover on what is moving there."""
        start = track.followed.get(before) or track.faces.get(before)
        if start is None or len(self._grays) < 2 or self._grays[-2][0] != before:
            return
        face = self._moved(start, track.size, self._grays[-2][2], self._grays[-1][2])
        if face:
            track.followed[index] = face

    def _follow_back(self, track: _Track, index: int) -> None:
        """A new face was probably there a moment before it was detected."""
        face = track.faces[index]
        for (i, _, old), (_, _, new) in zip(reversed(list(self._grays)[:-1]), reversed(self._grays)):
            face = self._moved(face, track.size, new, old)
            if face is None:
                break
            track.followed[i] = face

    def _straighten(self, frame, pairs):
        """Heads do not jump to another tilt. If one seems to, look again from
        the tilt it had a moment ago."""
        result = []
        for track, face in pairs:
            tilt = face_angle(track.last_face)
            if face.kind == "face" and abs(_difference(face_angle(face), tilt)) > 0.35:
                again = self.detector.look_near(frame, face, tilt)
                if again and again.score > face.score - 0.1:
                    face = again
            result.append((track, face))
        return result

    @staticmethod
    def _keep_thumb(track: _Track, frame: np.ndarray, face: Face) -> None:
        value = face.score * min(face.box_h, 200)
        if value > track.thumb_value * 1.1:
            thumb = make_thumb(frame, face)
            if thumb is not None:
                track.thumb, track.thumb_value = thumb, value

    # --- after the last frame ---

    def finish(self) -> Analysis:
        tracks = self.done + self.active
        tracks = [t for t in tracks if self._believable(t)]
        tracks = [t for t in tracks if not self._ghost(t, tracks)]
        for track in tracks:
            # The label can flip between frames. Keep one, and if in doubt the
            # one that gets covered.
            kinds = [face.kind for face in track.faces.values()]
            if kinds[0] in CHESTS:
                kind = "breasts" if kinds.count("breasts") >= 0.2 * len(kinds) else "male_chest"
                track.faces = {i: replace(face, kind=kind) for i, face in track.faces.items()}
                track.followed = {i: replace(face, kind=kind) for i, face in track.followed.items()}
        analysis = Analysis(self.times, [], self.cuts, size=self._picture)
        for track in tracks:
            self._look_back(track, analysis)
            track.faces = _borrow_points(_steady(track.faces))
            track.followed = _borrow_points(track.followed)
        tracks.sort(key=lambda t: (min(t.faces), t.last_face.x))
        for number, track in enumerate(tracks, 1):
            # What was followed counts only where nothing was detected.
            seen = _borrow_points({**track.followed, **track.faces})
            faces = _complete(seen, self.times, *analysis.scene(min(track.faces)))
            person = Person(number, faces, track.thumb)
            doubts(person, self.times, self._picture)  # now, while this is still in the background
            analysis.people.append(person)
        return analysis

    def _believable(self, track: _Track) -> bool:
        """Drop likely false matches: one unsure sighting, or almost all weak."""
        need = 0.3 if next(iter(track.faces.values())).kind == "face" else 0.5
        if track.checked and track.confirmed < need * track.checked:
            return False
        large = np.median([_size(f) for f in track.faces.values()]) > 0.9 * self._short
        if large and track.checked and track.confirmed < 0.7 * track.checked:
            return False  # filling the whole picture takes better proof
        scores = [f.score for f in track.faces.values()]
        sure = self.detector.sure
        if len(self.steps) < 5 or max(scores) >= sure:
            return True
        strong = sum(s >= self.detector.threshold for s in scores)
        return len(scores) > 1 and (max(scores) >= sure - 0.1 or strong / len(scores) > 0.15)

    @staticmethod
    def _ghost(track: _Track, tracks: list[_Track]) -> bool:
        """A few oversized sightings around someone who is followed anyway."""
        if len(track.faces) > 5:
            return False
        for other in tracks:
            if other is track or len(other.faces) < 3 * len(track.faces):
                continue
            around = 0
            for i, face in track.faces.items():
                near = min(other.faces, key=lambda j: abs(j - i))
                near = other.faces[near] if abs(near - i) <= 6 else None
                if near and _size(face) > 1.6 * _size(near) and face.contains(*near.centre):
                    around += 1
            if around > len(track.faces) / 2:
                return True
        return False

    def _look_back(self, track: _Track, analysis: Analysis) -> None:
        """Extend a track to earlier frames through weak detections."""
        index = min(track.faces)
        start, _ = analysis.scene(index)
        face, missed = track.faces[index], 0
        for index in reversed([step for step in self.steps if start <= step < index]):
            if missed >= 4:
                break
            best = max(self.weak[index], key=lambda f: _likeness(face, f), default=None)
            if best is not None and _likeness(face, best) > 0.25:
                self.weak[index].remove(best)
                track.faces[index] = face = replace(best, kind=face.kind)
                missed = 0
            else:
                missed += 1


# --- Filling gaps and smoothing ----------------------------------------------


def _numbers(face: Face) -> np.ndarray:
    """A face as numbers that can be averaged: centre, size and points."""
    rest = _difference(face_angle(face), face.turn)
    c2, s2 = np.cos(rest) ** 2, np.sin(rest) ** 2
    w = face.box_w * c2 + face.box_h * s2
    h = face.box_h * c2 + face.box_w * s2
    return np.concatenate([face.centre, [w, h], face.points.ravel()]).astype(np.float64)


def _from_numbers(values: np.ndarray, turn: float, score: float, kind: str = "face") -> Face:
    cx, cy, w, h = values[:4]
    cos, sin = abs(np.cos(turn)), abs(np.sin(turn))
    out_w, out_h = w * cos + h * sin, w * sin + h * cos
    return Face(
        float(cx - out_w / 2), float(cy - out_h / 2), float(out_w), float(out_h),
        values[4:14].reshape(5, 2).astype(np.float32), score,
        turn=float(turn), box_w=float(w), box_h=float(h), kind=kind,
    )


def _complete(seen: dict[int, Face], times: list[float], start: int, end: int) -> dict[int, Face]:
    """Fill the gaps, smooth the path, and add a margin before and after."""
    known = sorted(seen)
    kind = seen[known[0]].kind
    first, last = known[0], known[-1]
    values = np.array([_numbers(seen[i]) for i in known])
    turns = np.unwrap([face_angle(seen[i]) for i in known])
    at = np.array([times[i] for i in known])
    frames = np.arange(first, last + 1)
    when = np.array([times[i] for i in frames])
    path = np.stack([np.interp(when, at, column) for column in values.T], 1)
    turn = np.interp(when, at, turns)

    if len(frames) >= 3:  # light smoothing against jitter; centred, so no lag
        kernel = np.array([0.25, 0.5, 0.25])
        path = np.stack([np.convolve(np.pad(c, 1, "edge"), kernel, "valid") for c in path.T], 1)
        turn = np.convolve(np.pad(turn, 1, "edge"), kernel, "valid")

    result = {
        int(i): _from_numbers(path[k], turn[k], seen[i].score if i in seen else 0.0, kind)
        for k, i in enumerate(frames)
    }

    def extend(edge: int, inner: int, step: int, limit: int) -> None:
        face = result[edge]
        gap = abs(times[edge] - times[inner]) or 1.0
        speed = (np.array(face.centre) - result[inner].centre) / gap
        i = edge + step
        while (i >= limit if step < 0 else i <= limit) and abs(times[i] - times[edge]) <= LEAD:
            away = abs(times[i] - times[edge])
            # Drift on for a moment, then stay put, and grow to stay safe.
            moved = _shifted(face, *(speed * min(away, 0.2)))
            grow = 1 + 0.4 * away
            values = _numbers(moved)
            values[2:4] *= grow
            result[i] = _from_numbers(values, face.turn, 0.0, kind)
            i += step

    reach = min(5, last - first)
    extend(first, first + reach, -1, start)
    extend(last, last - reach, 1, end)
    return result


# --- Whole videos ------------------------------------------------------------


def analyse(
    path: str | Path,
    detector: FaceDetector | BodyDetector,
    progress: Callable[[float], None] = lambda _: None,
    cancelled: Callable[[], bool] = lambda: False,
    rate: float = 0,
    helper: Callable[[], FaceDetector | BodyDetector] | None = None,
) -> Analysis:
    """`helper` makes more detectors like `detector`. With it, several threads
    examine pictures ahead of the tracking, which itself has to go in order."""
    reader = VideoReader(path)
    try:
        tracker = Tracker(detector)
        for time, picture, cut, ahead in _look_ahead(reader, tracker, rate, helper, cancelled):
            if ahead:
                pixels, found = ahead
                tracker.add_frame(time, pixels, cut, found.result())
            elif cut or tracker.due(time, rate):
                tracker.add_frame(time, picture(), cut)
            else:
                tracker.skip_frame(time)
            if reader.duration:
                progress(min(0.99, time / reader.duration))
        if not tracker.times:
            raise ValueError("No picture could be read from this video.")
        progress(1.0)
        return tracker.finish()
    finally:
        reader.close()


class _SharedDetectors:
    """Detectors take over 100 MB each, so all searches share them. There are
    never more than the power setting allows to work at the same time."""

    def __init__(self):
        self._lock = threading.Lock()
        self._idle: list[tuple[object, FaceDetector | BodyDetector]] = []
        self._busy = 0
        self._searches = 0

    def join(self) -> None:
        with self._lock:
            self._searches += 1

    def leave(self) -> None:
        with self._lock:
            self._searches -= 1
            if not self._searches:
                self._idle.clear()

    @contextmanager
    def borrow(self, make):
        """`make` creates a detector. Equal ones can stand in for each other."""
        with self._lock:
            self._busy += 1
            place = next((i for i, (kind, _) in enumerate(self._idle) if kind == make), None)
            detector = None if place is None else self._idle.pop(place)[1]
            while self._idle and self._busy + len(self._idle) > slots.limit:
                self._idle.pop(0)
        try:
            detector = detector or make()
            yield detector
        finally:
            with self._lock:
                self._busy -= 1
                if detector:
                    self._idle.append((make, detector))


_shared = _SharedDetectors()


@dataclass(frozen=True)
class _Make:
    """Creates detectors. Two of these are equal if their detectors are alike."""

    kind: str
    threshold: float
    setup: SearchSetup

    def __call__(self) -> FaceDetector | BodyDetector:
        setup = self.setup
        if self.kind == "face":
            return FaceDetector(self.threshold, setup.light, setup.gpu, streams=True)
        return BodyDetector(self.threshold, setup.light, setup.gpu, setup.large, streams=True)


def _look_ahead(reader: VideoReader, tracker: Tracker, rate: float, helper, cancelled):
    """Yield (time, picture, cut, None or (pixels, coming results)) in order."""
    if helper is None:
        for time, picture in reader.play_from(0.0):
            if cancelled():
                raise Cancelled()
            yield time, picture, tracker.new_scene(picture.tiny()), None
        return

    def examine(pixels: np.ndarray, number: int) -> list[Face]:
        with slots:
            if cancelled():
                raise Cancelled()
            with _shared.borrow(helper) as detector:
                detector.set_turn(number)
                return detector.detect_video(pixels, tracker.low)

    threads = min(MAX_HELPERS, os.cpu_count() or 1)
    pool = ThreadPoolExecutor(threads)
    waiting: deque = deque()
    number, pending, last = 0, 0, None
    _shared.join()
    try:
        for time, picture in reader.play_from(0.0):
            if cancelled():
                raise Cancelled()
            cut, ahead = tracker.new_scene(picture.tiny()), None
            if cut or last is None or not rate or time - last >= 0.999 / tracker.wanted_rate(rate):
                pixels, last = picture(), time
                ahead = pixels, pool.submit(examine, pixels, number)
                number, pending = number + 1, pending + 1
                most = max(1, min(threads, slots.limit) + 1)
                most = min(most, max(2, AHEAD_BYTES // pixels.nbytes))
            waiting.append((time, picture, cut, ahead))
            while pending > most or (waiting and not waiting[0][3]):
                item = waiting.popleft()
                pending -= item[3] is not None
                yield item
        while waiting:
            if cancelled():
                raise Cancelled()
            yield waiting.popleft()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        _shared.leave()


def search_video(
    path: str | Path,
    kind: str,
    threshold: float,
    setup: SearchSetup = SearchSetup(),
    progress: Callable[[float], None] = lambda _: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Analysis:
    """Search for one kind of thing: "face" or "body". See `join`."""
    make = _Make(kind, threshold, setup)
    return analyse(path, make(), progress, cancelled, setup.rate, make)


def join(current: Analysis | None, found: Analysis, kind: str, earlier: Analysis | None = None) -> Analysis:
    """Add one search's results to what is there, keeping the user's choices.

    The searches for faces and for body parts are independent and may finish in
    any order.
    """
    result = current or Analysis(found.times, [], found.cuts, size=found.size)
    number = result.highest
    for i, person in enumerate(found.people, 1):
        same = replace(person, number=number + i)
        same.__dict__.update({k: v for k, v in person.__dict__.items() if k not in same.__dict__})  # sums already done
        result.people = result.people + [same]
    result.top = result.highest
    result.searched = result.searched | {kind}
    result.renumbered = {}
    if earlier:
        mine = [p for p in earlier.people if (p.kind == "face") == (kind == "face")]
        result.adopt(replace(earlier, people=mine))
    return result


def _flow_step(old: np.ndarray, new: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Move a box (centre x, centre y, w, h) along with the picture inside it."""
    cx, cy, w, h = box
    spread = np.linspace(-0.4, 0.4, 9)
    gx, gy = np.meshgrid(cx + spread * w, cy + spread * h)
    points = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)[:, None]
    options = {"winSize": (15, 15), "maxLevel": 3}
    ahead, ok1, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None, **options)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(new, old, ahead, None, **options)
    points, ahead, back = points[:, 0], ahead[:, 0], back[:, 0]
    error = np.hypot(*(points - back).T)
    good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (error < 1.5)
    if good.sum() < 12:
        return None
    a, b = points[good], ahead[good]
    shift = np.median(b - a, 0)
    span_a = np.hypot(*(a - np.median(a, 0)).T)
    span_b = np.hypot(*(b - np.median(b, 0)).T)
    near = span_a > 1
    scale = float(np.clip(np.median(span_b[near] / span_a[near]), 0.95, 1.05)) if near.any() else 1.0
    result = np.array([cx + shift[0], cy + shift[1], w * scale, h * scale])
    height, width = new.shape
    inside = 0 <= result[0] < width and 0 <= result[1] < height
    return result if inside and min(result[2:]) > 4 else None


def follow_box(path: str | Path, analysis: Analysis, time: float, box, cancelled=lambda: False,
               kind: str = "face"):
    """Follow a hand-drawn box both ways from `time`. Returns (faces, thumbnail)."""
    x, y, w, h = box
    middle = analysis.index_at(time)
    first, last = analysis.scene(middle)
    times = analysis.times
    first = next(i for i in range(first, middle + 1) if times[i] >= times[middle] - DRAWN_REACH)
    grays: dict[int, np.ndarray] = {}
    scale, thumb = 1.0, None
    reader = VideoReader(path)
    try:
        for when, picture in reader.play_from(times[first]):
            if cancelled():
                raise Cancelled()
            i = analysis.index_at(when)
            if i > last or when > times[middle] + DRAWN_REACH:
                break
            pixels = picture()
            scale = min(1.0, FLOW_SIDE / max(pixels.shape[:2]))
            small = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            grays[i] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if i == middle:
                thumb = make_thumb(pixels, replace(Face.from_box(x, y, w, h), kind=kind))
    finally:
        reader.close()

    start = np.array([x + w / 2, y + h / 2, w, h]) * scale
    boxes = {middle: start}
    for step in (1, -1):
        current, i = start, middle
        while i + step in grays and i in grays:
            current = _flow_step(grays[i], grays[i + step], current)
            if current is None:
                break
            i += step
            boxes[i] = current
    seen = {}
    for i, value in boxes.items():
        cx, cy, bw, bh = value / scale
        seen[i] = replace(Face.from_box(cx - bw / 2, cy - bh / 2, bw, bh), kind=kind)
    faces = _complete(seen, times, *analysis.scene(middle))
    return {i: replace(face, manual=True) for i, face in faces.items()}, thumb
