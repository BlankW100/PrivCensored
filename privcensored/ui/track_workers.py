"""Background work for videos: finding everyone, and following a drawn box."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..media import Cancelled
from ..tracking import Analysis, follow_box, search_video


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

    def __init__(self, path: Path, threshold: float, faces: bool, body: bool):
        super().__init__()
        self.path, self.threshold = path, threshold
        self.faces, self.body = faces, body  # what to look for
        self.part = 0.0
        self.result = None  # (faces, 18+ parts), see tracking.join

    def _report(self, part: float) -> None:
        if int(part * 100) != int(self.part * 100):
            self.progress.emit(int(part * 100))
        self.part = part

    def work(self) -> None:
        self.result = search_video(
            self.path, self.threshold, self.faces, self.body, self._report, self.isInterruptionRequested
        )
        self.ready.emit(self.result)


class FollowWorker(_Worker):
    ready = Signal(object, object)  # faces, thumbnail

    def __init__(self, path: Path, analysis: Analysis, time: float, box, kind: str):
        super().__init__()
        self.path, self.analysis, self.time, self.box, self.kind = path, analysis, time, box, kind

    def work(self) -> None:
        self.ready.emit(*follow_box(
            self.path, self.analysis, self.time, self.box, self.isInterruptionRequested, self.kind
        ))
