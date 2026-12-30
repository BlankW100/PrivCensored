"""Plays a censored video in the preview, with the same tracked faces as the export."""
from __future__ import annotations

import threading
from pathlib import Path
from time import perf_counter

from PySide6.QtCore import QThread, Signal

from ..detector import FaceDetector, HoldFilter
from ..effects import Layer, apply_layers
from ..media import VideoReader, shrink

VIEW_SIDE = 1600


class Player(QThread):
    """Skips frames when the PC cannot keep up, so timing stays right."""

    frame_ready = Signal(object, float, object)  # picture, time, faces
    failed = Signal(str)

    def __init__(self, path: Path, start: float, layers: list[Layer], threshold: float,
                 faces_at=None, speed: float = 1.0):
        super().__init__()
        self.path, self.start_at, self.threshold = path, start, threshold
        self.faces_at = faces_at  # tracked faces, or None while still searching
        self.layers = layers  # replaced as a whole when the look changes
        self.speed = speed  # may change while playing
        self.show_original = False
        self.at_end = False  # played to the end, not stopped
        self._shown = threading.Event()
        self._shown.set()
        self._stop = threading.Event()

    def shown(self) -> None:
        self._shown.set()

    def stop(self) -> None:
        self._stop.set()
        self._shown.set()
        self.wait()

    def run(self) -> None:
        reader = None
        try:
            reader = VideoReader(self.path)
            detector = hold = None
            last_shown = None
            # Playback clock: video time `from_time` was on screen at `began`.
            began, from_time, speed = perf_counter(), self.start_at, self.speed
            for time, picture in reader.play_from(self.start_at):
                if self._stop.is_set():
                    return
                now = perf_counter()
                if speed != self.speed:
                    from_time += (now - began) * speed
                    began, speed = now, self.speed
                due = began + (time - from_time) / speed
                if last_shown is not None and now - due > 0.05 and now - last_shown < 0.4:
                    continue
                pixels = picture()
                if self.faces_at:
                    faces = self.faces_at(time)
                else:
                    if detector is None:
                        detector, hold = FaceDetector(self.threshold), HoldFilter()
                    faces = hold.update(detector.detect_video(pixels), time)
                pixels, small = shrink(pixels, faces, VIEW_SIDE)
                if not self.show_original:
                    pixels = apply_layers(pixels, small, self.layers, time)
                if last_shown is None:
                    # Do not count the start-up time.
                    began, from_time = perf_counter(), time
                    due = began
                early = due - perf_counter()
                if early > 0 and self._stop.wait(early):
                    return
                self._shown.wait()
                self._shown.clear()
                if self._stop.is_set():
                    return
                last_shown = perf_counter()
                self.frame_ready.emit(pixels, time, small)
            self.at_end = True
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            if reader:
                reader.close()
