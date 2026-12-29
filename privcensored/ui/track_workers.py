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

    def __init__(self, path: Path, threshold: float, earlier: Analysis | None = None):
        super().__init__()
        self.path, self.threshold = path, threshold
        self.earlier = earlier  # search whose choices are carried over
        self.part = 0.0
        self.result: Analysis | None = None

    def _report(self, part: float) -> None:
        if int(part * 100) != int(self.part * 100):
            self.progress.emit(int(part * 100))
        self.part = part

    def work(self) -> None:
        result = analyse(
            self.path, FaceDetector(self.threshold), self._report, self.isInterruptionRequested
        )
        if self.earlier:
            result.adopt(self.earlier)
        self.result = result
        self.ready.emit(result)


class FollowWorker(_Worker):
    ready = Signal(object, object)  # faces, thumbnail

    def __init__(self, path: Path, analysis: Analysis, time: float, box):
        super().__init__()
        self.path, self.analysis, self.time, self.box = path, analysis, time, box

    def work(self) -> None:
        self.ready.emit(*follow_box(
            self.path, self.analysis, self.time, self.box, self.isInterruptionRequested
        ))
