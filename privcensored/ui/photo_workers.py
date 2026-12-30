"""Background work for photos, so the window never has to wait.

`PhotoLoader` opens pictures, and the ones next to them in the list, so going
to the next one is instant. `PhotoFinder` searches all photos one by one, the
open one first. It also searches the frame of a video that is on screen, while
the search of the whole video is still running.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from ..body import BodyDetector
from ..detector import FaceDetector
from ..media import load_image, shrink
from ..report import note
from ..tracking import make_thumb

KEPT_PICTURES = 4
KEPT_DETECTORS = 3


class _QueueWorker(QThread):
    """Takes one thing after another from `self._queue`, which may be replaced
    at any time by something more urgent."""

    def __init__(self):
        super().__init__()
        self._queue: list = []
        self._running = None
        self._ended = False
        self._change = threading.Condition()

    def ask(self, things: list) -> None:
        """Do these next, in this order, and forget what was asked before."""
        with self._change:
            self._queue = [thing for thing in things if thing != self._running]
            self._change.notify()
        if things and not self.isRunning() and not self._ended:
            self.start()

    @property
    def busy(self) -> bool:
        with self._change:
            return self._running is not None or bool(self._queue)

    def end(self) -> None:
        with self._change:
            self._ended, self._queue = True, []
            self._change.notify()
        self.wait()

    def run(self) -> None:
        while True:
            with self._change:
                self._running = None
                self._change.wait_for(lambda: self._queue or self._ended)
                if self._ended:
                    return
                self._running = self._queue.pop(0)
            self.work(self._running)

    def work(self, thing) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class Picture:
    pixels: np.ndarray  # full size
    view: np.ndarray  # shrunk for the screen


class PhotoLoader(_QueueWorker):
    loaded = Signal(object, object, str)  # path, Picture or None, what went wrong

    def __init__(self, side: int):
        super().__init__()
        self._side = side
        self._kept: OrderedDict[Path, tuple[int, Picture]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, path: Path) -> Picture | None:
        """The picture, if it is in memory and the file did not change."""
        with self._lock:
            kept = self._kept.get(path)
            if not kept:
                return None
            try:
                same = path.stat().st_mtime_ns == kept[0]
            except OSError:
                same = False
            if not same:
                del self._kept[path]
                return None
            self._kept.move_to_end(path)
            return kept[1]

    def load(self, path: Path) -> Picture:
        picture = self.get(path)
        if picture is None:
            changed = path.stat().st_mtime_ns
            pixels, _ = load_image(path)
            picture = Picture(pixels, shrink(pixels, [], self._side)[0])
            with self._lock:
                self._kept[path] = changed, picture
                while len(self._kept) > KEPT_PICTURES:
                    self._kept.popitem(last=False)
        return picture

    def work(self, path: Path) -> None:
        try:
            self.loaded.emit(path, self.load(path), "")
        except Exception as error:
            self.loaded.emit(path, None, str(error))


@dataclass(frozen=True)
class Task:
    """One search. `round` goes up when the user asks to search again."""

    path: Path
    kind: str  # "face" or "body"
    threshold: float
    large: bool
    round: int
    frame: np.ndarray | None = field(default=None, compare=False)  # of a video
    time: float = 0.0


class PhotoFinder(_QueueWorker):
    found = Signal(object, object, object, str)  # task, faces, small pictures, what went wrong

    def __init__(self, loader: PhotoLoader):
        super().__init__()
        self._loader = loader
        self._detectors: OrderedDict[tuple, FaceDetector | BodyDetector] = OrderedDict()

    def _detector(self, task: Task) -> FaceDetector | BodyDetector:
        key = task.kind, task.threshold, task.large and task.kind == "body"
        if key not in self._detectors:
            self._detectors[key] = (
                FaceDetector(task.threshold) if task.kind == "face" else BodyDetector(task.threshold, large=task.large)
            )
            while len(self._detectors) > KEPT_DETECTORS:
                self._detectors.popitem(last=False)
        self._detectors.move_to_end(key)
        return self._detectors[key]

    def work(self, task: Task) -> None:
        try:
            if task.frame is not None:
                self.found.emit(task, self._detector(task).detect_video(task.frame), [], "")
                return
            # Not kept in memory, so the pictures for the user are not pushed out.
            picture = self._loader.get(task.path)
            pixels = picture.pixels if picture else load_image(task.path)[0]
            note(f"photo search: {task.kind}, large {task.large}, {pixels.shape[1]}x{pixels.shape[0]}")
            faces = self._detector(task).detect_photo(pixels)
            self.found.emit(task, faces, [make_thumb(pixels, face) for face in faces], "")
        except Exception as error:
            note(f"photo search failed: {error}")
            self.found.emit(task, [], [], str(error))
