"""Saves the session for recovery in the background, and brings it back."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from pathlib import Path

from PySide6.QtCore import Signal

from ..media import VideoReader, is_image, load_image
from ..recovery import Vault
from ..report import note
from ..tracking import Choices, make_thumb
from .photo_workers import _QueueWorker


@dataclass
class Saved:
    """One open file, without pictures."""

    path: Path
    stamp: tuple[int, int]  # time and size, to notice a changed file
    layers: list[dict]
    sensitivity: int
    faces: list
    done: frozenset
    analysis: str | None = None  # name of the vault file with the search results
    choices: Choices | None = None  # videos: see `choices_of`
    outdated: dict[str, tuple[str, Choices]] = field(default_factory=dict)  # the same, see `MediaFile.outdated`


def stamp_of(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return 0, 0


def without_pictures(analysis):
    slim = copy.copy(analysis)
    slim.people = [
        replace(person, thumb=None, whole=tuple(replace(one, thumb=None) for one in person.whole))
        for person in analysis.people
    ]
    return slim


def choices_of(analysis) -> Choices:
    """What the user chose, small and without pictures. `Analysis.restore` brings
    it back. Drawn people are saved with the search results."""
    return analysis.state()._replace(drawn=None)


class Saver(_QueueWorker):
    """Writes the newest state. Search results are written once each, because
    they can be large."""

    def __init__(self, vault: Vault):
        super().__init__()
        self._vault = vault
        self._written: set[str] = set()

    def work(self, state) -> None:
        files, open_row, results = state
        try:
            for name, analysis in results.items():
                if name not in self._written:
                    self._vault.write(name, without_pictures(analysis))
                    self._written.add(name)
            self._vault.write("session", (files, open_row))
            self._vault.keep_only({"session", "exports", *results})
            self._written &= set(results)
        except Exception as error:
            note(f"recovery not saved: {type(error).__name__}")


class ThumbWorker(_QueueWorker):
    """Makes the small pictures again after a restart, from the originals."""

    made = Signal(object, object)  # path, person -> picture

    def work(self, thing) -> None:
        path, wanted = thing  # [(person, time, face)]
        thumbs = {}
        try:
            if is_image(path):
                pixels = load_image(path)[0]
                thumbs = {person: make_thumb(pixels, face) for person, _, face in wanted}
            else:
                reader = VideoReader(path)
                try:
                    for person, time, face in wanted:
                        thumbs[person] = make_thumb(reader.frame_at(time), face)
                finally:
                    reader.close()
        except Exception as error:
            note(f"small pictures not restored: {type(error).__name__}")
        self.made.emit(path, thumbs)
