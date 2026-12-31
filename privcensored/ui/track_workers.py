"""Background work for videos: finding everyone, and following a drawn box."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..media import Cancelled
from ..engine import engine_name, gpu_test
from ..tracking import Analysis, SearchSetup, follow_box, search_video


class _Worker(QThread):
    failed = Signal(str)

    _ending: set[_Worker] = set()  # stopped, but still finishing their last picture

    def stop_soon(self) -> None:
        """Stop without making the window wait for it."""
        self.requestInterruption()
        # Qt crashes if a thread is thrown away while it runs, so hold on to it.
        # Those that ended since are let go here, on the window's thread.
        _Worker._ending = {worker for worker in _Worker._ending if not worker.isFinished()} | {self}

    @classmethod
    def any_ending(cls) -> bool:
        return any(worker.isRunning() for worker in _Worker._ending)

    @classmethod
    def wait_for_all(cls) -> None:
        for worker in list(cls._ending):
            worker.wait()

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

    def __init__(self, path: Path, kind: str, threshold: float, setup: SearchSetup):
        super().__init__()
        self.path, self.kind = path, kind  # "face" or "body"
        self.threshold, self.setup = threshold, setup
        self.part = 0.0
        self.result: Analysis | None = None

    def _report(self, part: float) -> None:
        if int(part * 100) != int(self.part * 100):
            self.progress.emit(int(part * 100))
        self.part = part

    def work(self) -> None:
        self.result = search_video(
            self.path, self.kind, self.threshold, self.setup, self._report, self.isInterruptionRequested
        )
        self.result.checks()  # slow the first time for long videos, so not in the window
        self.ready.emit(self.result)


class GpuTestWorker(_Worker):
    ready = Signal(object)  # GpuTest
    advanced = Signal(float, str)  # 0 to 1, what it is doing

    def work(self) -> None:
        self.ready.emit(gpu_test(self.advanced.emit))


class EngineWorker(_Worker):
    ready = Signal(str)

    def work(self) -> None:
        self.ready.emit(engine_name())


class FollowWorker(_Worker):
    ready = Signal(object, object)  # faces, thumbnail

    def __init__(self, path: Path, analysis: Analysis, time: float, box, kind: str):
        super().__init__()
        self.path, self.analysis, self.time, self.box, self.kind = path, analysis, time, box, kind

    def work(self) -> None:
        self.ready.emit(*follow_box(
            self.path, self.analysis, self.time, self.box, self.isInterruptionRequested, self.kind
        ))
