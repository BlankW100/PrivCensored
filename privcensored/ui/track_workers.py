"""Background work for videos: finding everyone, and following a drawn box."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..detector import FaceDetector
from ..media import Cancelled
from ..tracking import Analysis, analyse, follow_box


class _Worker(QThread):
    failed = Signal(str)

    def stop(self) -> None:
        self.requestInterruption()
        self.wait()

    def run(self) -> None:
        try:
            self.work()
        except Cancelled:
            pass
        except Exception as error:
            self.failed.emit(str(error))


class AnalysisWorker(_Worker):
    progress = Signal(int)
    ready = Signal(object)

    def __init__(self, path: Path, threshold: float):
        super().__init__()
        self.path, self.threshold = path, threshold

    def work(self) -> None:
        self.ready.emit(analyse(
            self.path, FaceDetector(self.threshold),
            lambda part: self.progress.emit(int(part * 100)), self.isInterruptionRequested,
        ))


class FollowWorker(_Worker):
    ready = Signal(object, object)  # faces, thumbnail

    def __init__(self, path: Path, analysis: Analysis, time: float, box):
        super().__init__()
        self.path, self.analysis, self.time, self.box = path, analysis, time, box

    def work(self) -> None:
        self.ready.emit(*follow_box(
            self.path, self.analysis, self.time, self.box, self.isInterruptionRequested
        ))
