"""An open file with everything the user chose for it, and what the lists show of it."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..body import PARTS
from ..detector import Face
from ..effects import EFFECTS, REGIONS, Layer, is_covered, layer_covers, wants_body, wants_faces
from ..media import is_image
from ..tracking import Analysis

DEFAULT_SENSITIVITY = 40
KIND_NAMES = {"face": "Faces", "body": "18+"}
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
    state: str  # "covered" or "visible", as it will be in the export
    drawn: bool = False
    left_out: bool = False  # the look does not cover this kind
    time: str = ""  # videos: when they are seen, such as "0:02 - 0:05"

    @property
    def body(self) -> bool:
        return self.kind != "face"


class Span(NamedTuple):
    """A piece of a lane, in seconds."""

    start: float
    end: float
    state: str  # as in Card


@dataclass
class Lane:
    card: Card
    parts: list[Span]


@dataclass
class MediaFile:
    path: Path
    layers: list[Layer] = field(default_factory=lambda: [Layer()])
    sensitivity: int = DEFAULT_SENSITIVITY
    faces: list[Face] = field(default_factory=list)  # photos
    done: frozenset[str] = frozenset()  # photos: searched for "face", "body"
    analysis: Analysis | None = None  # videos, once searched
    outdated: Analysis | None = None  # choices to carry into the next search
    problems: dict[str, str] = field(default_factory=dict)  # kind -> why the search failed
    thumbs: dict[int, object] = field(default_factory=dict)  # photos: person -> small picture
    undo: list[Step] = field(default_factory=list)
    redo: list[Step] = field(default_factory=list)
    round: int = 0  # photos: goes up with every new search
    pictures: int = 0  # goes up when the small picture has to be made again
    _seen: dict[int, tuple] = field(default_factory=dict, repr=False)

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
        names = (f"{REGIONS[l.region]} {EFFECTS[l.effect].split(' (')[0].lower()}" for l in self.layers)
        return " + ".join(names) or "No censoring"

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
        return any(layer_covers(layer, face) for layer in self.layers)

    def knows(self, person: int) -> bool:
        if self.photo:
            return any(face.person == person for face in self.faces)
        return bool(self.analysis) and any(p.number == person for p in self.analysis.people)

    def person(self, number: int):
        """Videos: the tracked person."""
        return next(p for p in self.analysis.people if p.number == number)

    def face_of(self, person: int) -> Face:
        """This person as a face, with the user's choices."""
        if self.photo:
            return next(f for f in self.faces if f.person == person)
        found = self.person(person)
        return replace(next(iter(found.faces.values())), person=person, manual=found.drawn,
                       enabled=person not in self.analysis.visible, forced=person in self.analysis.forced)

    def cards(self) -> list[Card]:
        """Everyone the look is about, faces first."""
        if self.photo:
            found = [(f, f.manual, self.thumbs.get(f.person)) for f in self.faces]
        elif self.analysis:
            found = [(self.face_of(p.number), p.drawn, p.thumb) for p in self.analysis.people]
        else:
            return []
        cards, count = [], {}
        for face, drawn, thumb in sorted(found, key=lambda item: item[0].kind != "face"):
            count[face.kind] = n = count.get(face.kind, 0) + 1
            if self.wants(face.kind):
                name = f"Face {n}" if face.kind == "face" else PARTS[face.kind] + (f" {n}" if n > 1 else "")
                state = "covered" if is_covered(face, self.layers) else "visible"
                cards.append(Card(face.person, name, face.kind, thumb, state, drawn, not self.fits(face),
                                  "" if self.photo else self._when(face.person)))
        return cards

    def _facts(self, number: int) -> tuple:
        """(faces, seen, runs of frames), kept because long videos have many frames."""
        person = self.person(number)
        known = self._seen.get(number)
        if not known or known[0] is not person.faces:
            frames = np.sort(np.fromiter(person.faces, int, len(person.faces)))
            breaks = np.flatnonzero(np.diff(frames) > 1)
            runs = list(zip(frames[[0, *(breaks + 1)]].tolist(), frames[[*breaks, -1]].tolist()))
            known = self._seen[number] = person.faces, person.seen, runs
        return known

    def _when(self, number: int) -> str:
        start, end = (clock(self.analysis.times[i]) for i in self._facts(number)[1])
        return start if start == end else f"{start} - {end}"

    def lanes(self, cards: list[Card]) -> list[Lane]:
        """Videos: when each of these is there, and covered or not."""
        if not self.analysis:
            return []
        times = self.analysis.times
        after = [*times[1:2], times[-1] + (times[-1] - times[0]) / max(1, len(times) - 1)][-1]

        def end(frame: int) -> float:
            return times[frame + 1] if frame + 1 < len(times) else after

        return [
            Lane(card, [Span(times[a], end(b), card.state) for a, b in self._facts(card.person)[2]])
            for card in cards
        ]
