"""Runs exports in the background so the window stays responsive."""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from .. import recovery
from ..body import BodyDetector
from ..detector import Face, FaceDetector, same_face
from ..effects import Layer, is_covered, renumber_looks
from ..media import Cancelled, export_photo, export_video, is_image, load_image, make_zip, output_path, partial_path
from ..tracking import Analysis, SearchSetup, join, search_video
from .track_workers import AnalysisWorker


@dataclass
class Job:
    source: Path
    layers: list[Layer]
    threshold: float
    suffix: str
    missing: tuple[str, ...]  # what still has to be searched: "face", "body"
    faces: list[Face]  # photos: what was found so far
    analysis: Analysis | None = None  # videos already searched
    earlier: dict[str, Analysis] = field(default_factory=dict)  # kind -> choices to carry into a new search
    searchers: dict[str, AnalysisWorker] = field(default_factory=dict)  # running searches
    setup: SearchSetup = SearchSetup()


class ExportWorker(QThread):
    """`target` is a file for one job, a folder for several, or a .zip."""

    progress = Signal(int, str)
    searched = Signal(object, str, object)  # path, kind, results
    finished_all = Signal(int, list, bool)  # files saved, notes, cancelled

    def __init__(self, jobs: list[Job], target: Path, mode: str, quality: int):
        super().__init__()
        self.jobs, self.target, self.mode, self.quality = jobs, target, mode, quality
        self._scratch: list[Path] = []  # removed if the app crashes meanwhile

    def run(self) -> None:
        notes: list[str] = []
        saved: list[Path] = []
        count, stopped = 0, False
        try:
            if self.mode == "zip":
                with tempfile.TemporaryDirectory(prefix="privcensored_") as folder:
                    self._scratch = [Path(folder), partial_path(self.target)]
                    self._run_jobs(Path(folder), saved, notes)
                    if saved:
                        self.progress.emit(99, self.target.name)
                        make_zip(saved, self.target)
                        count = len(saved)
            else:
                self._run_jobs(self.target, saved, notes)
        except Cancelled:
            stopped = True
        except Exception as error:
            notes.append(f"Export stopped: {error}")
        if self.mode != "zip":
            count = len(saved)
        recovery.exporting([])
        self.finished_all.emit(count, notes, stopped)

    def _run_jobs(self, place: Path, saved: list[Path], notes: list[str]) -> None:
        for number, job in enumerate(self.jobs):
            name = job.source.name

            def report(part: float, number=number, name=name):
                self.progress.emit(int((number + part) / len(self.jobs) * 100), name)

            if self.isInterruptionRequested():
                raise Cancelled()
            report(0)
            target = place if self.mode == "file" else output_path(job.source, place, job.suffix)
            recovery.exporting([*self._scratch, partial_path(target)])
            try:
                if target.resolve() == job.source.resolve():
                    raise ValueError("choose another name, so the original is not replaced")
                found = self._export(job, target, report)
                if not found:
                    notes.append(f"{name}: nothing was covered in it, please check it")
                saved.append(target)
            except Cancelled:
                raise
            except Exception as error:  # one bad file must not stop the rest
                notes.append(f"{name}: not saved, {error}")

    def _export(self, job: Job, target: Path, report) -> bool:
        if is_image(job.source):
            pixels, alpha = load_image(job.source)
            faces = job.faces
            for kind in job.missing:
                if kind == "face":
                    detector = FaceDetector(job.threshold)
                else:
                    detector = BodyDetector(job.threshold, large=job.setup.large)
                # The user's own choices win over a new search, like in the window.
                known = [f for f in faces if (f.kind == "face") == (kind == "face")]
                faces = faces + [
                    f for f in detector.detect_photo(pixels) if not any(same_face(f, old) for old in known)
                ]
            export_photo(target, pixels, alpha, faces, job.layers)
            return any(is_covered(face, job.layers) for face in faces)
        analysis, share = job.analysis, 0.5 if job.missing else 0.0
        for number, kind in enumerate(job.missing):
            step = share / len(job.missing)
            analysis = self._search(job, kind, analysis, lambda p, n=number: report((n + p) * step))
        _, with_faces = export_video(
            job.source, target, job.layers, analysis.faces_at if analysis else lambda _time: [], self.quality,
            lambda p: report(share + p * (1 - share)), self.isInterruptionRequested,
        )
        return with_faces > 0

    def _search(self, job: Job, kind: str, current: Analysis | None, report) -> Analysis:
        found, searcher = None, job.searchers.get(kind)
        if searcher:  # already under way, so wait for it
            while not searcher.wait(100):
                if self.isInterruptionRequested():
                    raise Cancelled()
                report(searcher.part)
            found = searcher.result
        if found is None:
            found = search_video(
                job.source, kind, job.threshold, job.setup, report, self.isInterruptionRequested
            )
            self.searched.emit(job.source, kind, found)
        # The window adds the same results itself, so work on a copy here.
        result = join(current and replace(current), found, kind, job.earlier.get(kind))
        job.layers = renumber_looks(job.layers, result.renumbered, kind)
        return result
