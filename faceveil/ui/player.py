"""Plays a censored video in the preview, using the same search as the export."""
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

    frame_ready = Signal(object, float, int)  # picture, time, faces covered
    failed = Signal(str)

    def __init__(self, path: Path, start: float, layers: list[Layer], threshold: float):
        super().__init__()
        self.path, self.start_at, self.threshold = path, start, threshold
        self.layers = layers  # replaced as a whole when the look changes
        self.show_original = False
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
            detector, hold = FaceDetector(self.threshold), HoldFilter()
            began = last_shown = None
            for time, picture in reader.play_from(self.start_at):
                if self._stop.is_set():
                    return
                now = perf_counter()
                if began is None:
                    began = now - time
                behind = now - began - time
                if behind > 0.05 and now - last_shown < 0.5:
                    continue
                pixels = picture()
                faces = hold.update(detector.detect_video(pixels), time)
                pixels, small = shrink(pixels, faces, VIEW_SIDE)
                if not self.show_original:
                    pixels = apply_layers(pixels, small, self.layers, time, is_video=True)
                if last_shown is None:
                    began = perf_counter() - time  # do not count the start-up time
                early = began + time - perf_counter()
                if early > 0 and self._stop.wait(early):
                    return
                self._shown.wait()
                self._shown.clear()
                if self._stop.is_set():
                    return
                last_shown = perf_counter()
                self.frame_ready.emit(pixels, time, len(faces))
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            if reader:
                reader.close()
