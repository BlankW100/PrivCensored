"""An open file with everything the user chose for it, and what the lists show of it."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..body import PARTS
from ..detector import Face
from ..effects import (
    EFFECTS, REGIONS, Layer, general_layers, is_covered, layers_for, person_layer, wants_body, wants_faces,
)
from ..media import is_image
from ..tracking import Analysis, Check, Part

DEFAULT_SENSITIVITY = 40
KIND_NAMES = {"face": "Faces", "body": "18+"}
STYLE_NAMES = {**EFFECTS, "cover": "Bar", "image": "Image"}
UNDO_STEPS = 100


def copy_look(layers: list[Layer]) -> list[Layer]:
    return [Layer(**layer.to_dict()) for layer in layers]


def clock(seconds: float, parts: bool = False) -> str:
    """0:14, or with `parts` 0:14.2"""
    tenths = int(seconds * 10 + 1e-6)
    minutes, rest = divmod(tenths // 10, 60)
    hours, minutes = divmod(minutes, 60)
    text = f"{hours}:{minutes:02d}:{rest:02d}" if hours else f"{minutes}:{rest:02d}"
    return f"{text}.{tenths % 10}" if parts else text


def read_clock(text: str) -> float | None:
    """The seconds in 14.2, 0:14.2 or 1:02:03. None if it is not a time."""
    pieces = text.strip().replace(",", ".").split(":")
    try:
        numbers = [int(piece) for piece in pieces[:-1]] + [float(pieces[-1])]
    except ValueError:
        return None
    if len(numbers) > 3 or not all(0 <= number < 1e6 for number in numbers):  # also refuses nan
        return None
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60 + number
    return seconds


class Step(NamedTuple):
    """One state to come back to with Undo or Redo."""

    choices: object  # photos: the faces. Videos: Analysis.state(), or None while it is not searched
    layers: list[Layer]


@dataclass
class Card:
    """What the lists show of one person or body part."""

    person: int
    name: str
    kind: str
    thumb: np.ndarray | None  # BGR
    # As it will be in the export: "covered", "visible" or "partly". "check" is
    # covered too, but there is a moment where the app may have missed them.
    state: str
    drawn: bool = False
    own: bool = False  # has a look of their own
    left_out: bool = False  # the look does not cover this kind
    time: str = ""  # videos: when they are seen, such as "0:02 - 0:05"
    style: str = ""  # the effect that covers them

    @property
    def body(self) -> bool:
        return self.kind != "face"


@dataclass
class Lane:
    """Videos: when someone is there and covered or not, in seconds."""

    card: Card
    parts: list[Part]
    checks: list[Check]
    keys: list[float]  # where the cover was moved by hand


@dataclass
class MediaFile:
    path: Path
    layers: list[Layer] = field(default_factory=lambda: [Layer()])
    sensitivity: int = DEFAULT_SENSITIVITY
    faces: list[Face] = field(default_factory=list)  # photos
    done: frozenset[str] = frozenset()  # photos: searched for "face", "body"
    analysis: Analysis | None = None  # videos, once searched
    outdated: dict[str, Analysis] = field(default_factory=dict)  # kind -> choices to carry into the next search
    problems: dict[str, str] = field(default_factory=dict)  # kind -> why the search failed
    thumbs: dict[int, object] = field(default_factory=dict)  # photos: person -> small picture
    undo: list[Step] = field(default_factory=list)
    redo: list[Step] = field(default_factory=list)
    round: int = 0  # photos: goes up with every new search
    pictures: int = 0  # goes up when the small picture has to be made again
    _made: tuple | None = field(default=None, repr=False)  # see `lanes`

    @property
    def photo(self) -> bool:
        return is_image(self.path)

    @property
    def threshold(self) -> float:
        return 1 - self.sensitivity / 100

    @property
    def missing(self) -> tuple[str, ...]:
        """What the look needs but has not been searched for yet."""
        done = self.done if self.photo else self.analysis.searched if self.analysis else ()
        wanted = {"face": wants_faces(self.layers), "body": wants_body(self.layers)}
        return tuple(kind for kind, want in wanted.items() if want and kind not in done)

    @property
    def waiting(self) -> list[str]:
        """Videos: searches that still have to be started."""
        return [] if self.photo else [kind for kind in self.missing if kind not in self.problems]

    @property
    def ready(self) -> bool:
        """Videos: are the faces known, so they can be changed by hand?"""
        return self.analysis is not None and "face" not in self.missing

    @property
    def look(self) -> str:
        """The look in words."""
        names = (f"{REGIONS[l.region]} {EFFECTS[l.effect].split(' (')[0].lower()}" for l in general_layers(self.layers))
        own = len({layer.person for layer in self.layers} - {None})
        return (" + ".join(names) or "No censoring") + (f", {own} own look{'s' if own > 1 else ''}" if own else "")

    # --- undo and redo ---

    def now(self) -> Step:
        choices = list(self.faces) if self.photo else self.analysis.state() if self.analysis else None
        return Step(choices, copy_look(self.layers))

    def remember(self) -> None:
        self.undo.append(self.now())
        del self.undo[:-UNDO_STEPS]
        self.redo.clear()

    def go_back(self, forward: bool = False) -> bool:
        """Undo, or redo. The list of layers stays the same object."""
        source, other = (self.redo, self.undo) if forward else (self.undo, self.redo)
        if not source:
            return False
        other.append(self.now())
        step = source.pop()
        if self.layers != step.layers:  # else the panel goes on with the layers it shows
            self.layers[:] = copy_look(step.layers)
        if step.choices is not None:
            if self.photo:
                self.faces = step.choices
            elif self.analysis:
                self.analysis.restore(step.choices)
        return True

    # --- who is in it ---

    def wants(self, kind: str) -> bool:
        """Is this kind covered by any layer? If not, there is no use listing it."""
        return wants_faces(self.layers) if kind == "face" else wants_body(self.layers)

    def fits(self, face: Face) -> bool:
        """Does the look cover this kind?"""
        return bool(layers_for(self.layers, face))

    def own_look(self, person: int) -> bool:
        return any(layer.person == person for layer in self.layers)

    def knows(self, person: int) -> bool:
        if self.photo:
            return any(face.person == person for face in self.faces)
        return bool(self.analysis) and self.analysis.person(person) is not None

    def face_of(self, person: int) -> Face:
        """This person as a face, with the user's choices."""
        if self.photo:
            return next(f for f in self.faces if f.person == person)
        found = self.analysis.person(person)
        return replace(next(iter(found.faces.values())), person=person, manual=found.drawn,
                       enabled=person not in self.analysis.visible, forced=person in self.analysis.forced)

    def _numbers(self) -> dict[int, int]:
        """Person -> the number in the name. Joining two people changes no other name."""
        if self.photo:
            found = [(face.person, face.kind) for face in self.faces]
        else:
            found = [(one.number, one.kind) for p in self.analysis.people for one in p.whole or (p,)]
        numbers, count = {}, {}
        for person, kind in sorted(found):
            numbers[person] = count[kind] = count.get(kind, 0) + 1
        return numbers

    def _card(self, face: Face, thumb, number: int) -> Card:
        name = f"Face {number}" if face.kind == "face" else PARTS[face.kind] + (f" {number}" if number > 1 else "")
        layer = person_layer(self.layers, face)
        return Card(face.person, name, face.kind, thumb, "covered" if is_covered(face, self.layers) else "visible",
                    face.manual, self.own_look(face.person), layer is None, style=layer.effect if layer else "")

    def cards(self) -> list[Card]:
        """Everyone the look is about, faces first."""
        if not self.photo:
            return [lane.card for lane in self.lanes()]
        numbers = self._numbers()
        return [self._card(face, self.thumbs.get(face.person), numbers[face.person])
                for face in sorted(self.faces, key=lambda face: face.kind != "face") if self.wants(face.kind)]

    def checks(self) -> list[Check]:
        """Videos: the moments the user should look at."""
        if not self.analysis:
            return []
        kinds = {p.number: p.kind for p in self.analysis.people}
        return [check for check in self.analysis.checks(self.layers) if self.wants(kinds[check.person])]

    def lanes(self) -> list[Lane]:
        """Videos: the cards with what happens over time. Made only once after a change."""
        a = self.analysis
        if not a:
            return []
        # These are only ever replaced, never changed in place. Pictures can come later.
        now = [a, a.people, a.visible, a.forced, a.adjust, a.parts, a.checked, *(p.thumb for p in a.people)]
        if self._made and self._made[1] == self.layers and len(now) == len(self._made[0]) and all(
                one is two for one, two in zip(now, self._made[0])):
            return self._made[2]
        lanes = self._make_lanes()
        self._made = now, copy_look(self.layers), lanes
        return lanes

    def _make_lanes(self) -> list[Lane]:
        lanes, numbers, checks = [], self._numbers(), self.checks()
        for person in sorted(self.analysis.people, key=lambda p: p.kind != "face"):
            if not self.wants(person.kind):
                continue
            card = self._card(self.face_of(person.number), person.thumb, numbers[person.number])
            mine = [check for check in checks if check.person == person.number]
            parts = self.analysis.lane(person.number, self.layers, [])
            states = {part.state for part in parts}
            if states == {"covered"}:
                bare = any(not check.done and check.covered is not True for check in mine)
                card.state = "check" if bare else "covered"
            else:
                card.state = "partly" if "covered" in states else "visible"
            start, end = (clock(self.analysis.times[i]) for i in person.seen)
            card.time = start if start == end else f"{start} - {end}"
            lanes.append(Lane(card, parts, mine, self.analysis.keys(person.number)))
        return lanes
