"""The part of the main window that runs the searches in the background."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
from PySide6.QtWidgets import QApplication, QMessageBox

from ..detector import Face, same_face
from ..effects import renumber_looks
from ..engine import forget_gpu_test
from ..power import searches_for, slots, stay_awake
from ..report import note
from ..tracking import Analysis, join
from .model import KIND_NAMES, MediaFile, clock, copy_look
from .photo_workers import Task
from .track_workers import AnalysisWorker, FollowWorker, GpuTestWorker


class Searches:
    # Part of `MainWindow`.

    # --- photos, and the frame of a video that is on screen ---

    def _search_photos(self) -> None:
        """Say what the background should search now, the open file first."""
        large = self.options.large
        tasks = [
            Task(file.path, kind, file.threshold, large, file.round)
            for file in sorted(self.media, key=lambda f: f is not self.file) if file.photo
            for kind in file.missing if kind not in file.problems
        ]
        if self.frame_task:
            tasks.insert(0, self.frame_task)
        self.finder.ask(tasks)

    def _on_photo_searched(self, task: Task, found: list[Face], thumbs: list, problem: str) -> None:
        if task.frame is not None:
            self._on_frame_searched(task, found)
            return
        file = self._file_for(task.path)
        if not file or task.round != file.round or task.kind not in file.missing:
            return  # removed, turned off or searched again meanwhile
        if problem:
            file.problems[task.kind] = problem
        else:
            # Keep what the user changed by hand, also while this was running.
            known = [f for f in file.faces if (f.kind == "face") == (task.kind == "face")]
            pairs = [(f, t) for f, t in zip(found, thumbs) if not any(same_face(f, old) for old in known)]
            # Undo can bring back faces that were removed, so their numbers stay taken.
            taken = file.faces + [face for step in file.undo + file.redo for face in step.choices]
            new = self._numbered([f for f, _ in pairs], taken)
            file.thumbs.update({face.person: thumb for face, (_, thumb) in zip(new, pairs)})
            file.faces, file.done = file.faces + new, file.done | {task.kind}
            for steps in (file.undo, file.redo):
                steps[:] = [step._replace(choices=step.choices + new) for step in steps]
        self._show_status(file)
        if file is self.file and self.frame is not None:
            self._faces_changed()
            self._update_state()

    @staticmethod
    def _numbered(new: list[Face], taken: list[Face]) -> list[Face]:
        start = max((face.person for face in taken), default=0) + 1
        return [replace(face, person=start + i) for i, face in enumerate(new)]

    def _find_in_frame(self, pixels) -> list[Face]:
        """Faces known for the video frame on screen. If the video was not
        searched yet, the background looks at this frame and shows them soon."""
        known = self.file.analysis.faces_at(self.time) if self.file.analysis else []
        if "face" in self.file.missing:
            self.frame_task = Task(self.file.path, "face", self.file.threshold, False, 0, pixels, self.time)
            self._search_photos()
        return known

    def _on_frame_searched(self, task: Task, found: list[Face]) -> None:
        if task is not self.frame_task:
            return  # the user is somewhere else by now
        self.frame_task = None
        if self.file and self.reader and not self.player and "face" in self.file.missing:
            # Not numbers of real people, or somebody's own look would be used for them.
            self.faces = self.faces + [replace(face, person=100_000 + i) for i, face in enumerate(found)]
            self._render()
            self._update_info()

    def _detect_again(self) -> None:
        file = self.file
        if not file:
            return
        self._stop_follow()
        self._forget_results(file)
        self._search_next()
        if self.frame is None:
            return  # still opening, or it cannot be opened
        if self.reader:
            self.faces = self._find_in_frame(self.frame)
        self._choose([])
        self._faces_changed()
        self._update_state(info=False)

    def _forget_results(self, file: MediaFile) -> None:
        """Search this file anew, but keep everything the user changed by hand."""
        file.undo.clear()
        file.redo.clear()
        file.problems = {}
        self.panel.forget_people(file.layers)
        if file.photo:
            file.faces = [f for f in file.faces if f.manual or not f.enabled or f.forced or f.adjust
                          or file.own_look(f.person)]
            file.done = frozenset()
            file.thumbs = {f.person: file.thumbs[f.person] for f in file.faces if f.person in file.thumbs}
            file.round += 1
        else:
            self._stop_searches(file.path)
            if file.analysis:  # one kind may still wait for its new search, then its older choices count
                drawn = {"face" if p.kind == "face" else "body" for p in file.analysis.people}
                file.outdated = {**file.outdated, **dict.fromkeys(file.analysis.searched | drawn, file.analysis)}
            file.analysis = None
        self._show_status(file)

    # --- videos ---

    def _gpu_clicked(self, on: bool) -> None:
        self.settings.setValue("gpu", on)
        if on and not self.gpu_tester:
            forget_gpu_test()
            self.options.gpu.setEnabled(False)
            self.options.show_test(0, "Starting")
            self.gpu_tester = GpuTestWorker()
            self.gpu_tester.advanced.connect(self.options.show_test)
            self.gpu_tester.ready.connect(self._gpu_tested)
            self.gpu_tester.start()

    def _gpu_tested(self, test) -> None:
        self.gpu_tester.wait()
        self.gpu_tester = None
        self.options.gpu.setEnabled(True)
        self.options.gpu.setChecked(test.usable)
        self.settings.setValue("gpu", test.usable)
        self.settings.setValue("gpu_card", test.card)
        text = test.text + (" It is used for videos you search from now on." if test.usable else "")
        self.options.show_test_result(text)
        if not self.options.isVisible():
            QMessageBox.information(self, "PrivCensored", text)

    def _search_next(self) -> None:
        """Start as many searches as allowed, the open file first."""
        self._search_photos()
        if self.worker or self.live_page.on:
            return  # the live picture needs the processor. Videos that are being searched go on
        waiting = [
            (file, kind) for file in self.media for kind in file.waiting
            if (file.path, kind) not in self.searchers
        ]
        waiting.sort(key=lambda item: item[0] is not self.file)
        if self._nothing_runs():
            # Searches spread their pictures over the threads themselves.
            # Everything else is fastest when OpenCV does that.
            cv2.setNumThreads(1 if waiting else -1)
        for file, kind in waiting[: max(0, searches_for(slots.limit) - len(self.searchers))]:
            searcher = AnalysisWorker(file.path, kind, file.threshold, self.options.setup())
            self.searchers[file.path, kind] = searcher
            searcher.progress.connect(self._on_search_progress)
            searcher.ready.connect(self._on_search_done)
            searcher.failed.connect(self._on_search_failed)
            self._show_status(file)
            note(f"video search started: {kind}, {searcher.setup}, {slots.limit} threads")
            searcher.start()
        self._stay_awake()

    def _nothing_runs(self) -> bool:
        """OpenCV's number of threads must not change while something uses it."""
        return not (
            self.searchers or self.player or self.worker or self.follower or self.finder.busy or self.loader.busy
            or self.strip_painter.busy or AnalysisWorker.any_ending()
        )

    def _stay_awake(self) -> None:
        stay_awake(bool(self.searchers or self.worker or self.live_page.on))

    def _stop_searches(self, path: Path, keep: tuple[str, ...] = ()) -> None:
        for kind in KIND_NAMES.keys() - set(keep):
            searcher = self.searchers.pop((path, kind), None)
            if searcher:
                searcher.stop_soon()

    def _finished_search(self) -> AnalysisWorker | None:
        """The search that sent this signal, unless it was stopped meanwhile."""
        searcher = self.sender()
        if searcher is None:  # it was stopped a moment ago
            return None
        if self.searchers.get((searcher.path, searcher.kind)) is not searcher:
            return None
        searcher.wait()
        return self.searchers.pop((searcher.path, searcher.kind))

    def _file_for(self, path: Path) -> MediaFile | None:
        return next((file for file in self.media if file.path == path), None)

    def _on_search_progress(self, _percent: int) -> None:
        searcher = self.sender()
        if searcher is None:  # it was stopped a moment ago
            return
        file = self._file_for(searcher.path)
        if file and self.searchers.get((searcher.path, searcher.kind)) is searcher:
            self._show_status(file, picture=False)

    def _on_search_failed(self, text: str) -> None:
        searcher = self._finished_search()
        if not searcher:
            return
        file = self._file_for(searcher.path)
        if file:
            file.problems[searcher.kind] = text
            self._show_status(file)
        self._search_next()

    def _on_search_done(self, found) -> None:
        searcher = self._finished_search()
        if not searcher:
            return
        self._keep_analysis(searcher.path, searcher.kind, found)
        note(f"video search finished: {searcher.kind}")
        self._search_next()
        if not self.searchers and not self.isActiveWindow():
            QApplication.alert(self)  # flash the taskbar button

    def _keep_analysis(self, path: Path, kind: str, found: Analysis) -> None:
        file = self._file_for(path)
        if not file or (file.analysis and kind in file.analysis.searched):
            return
        file.analysis = join(file.analysis, found, kind, file.outdated.pop(kind, None))
        for layers in (file.layers, *(step.layers for step in file.undo + file.redo)):
            layers[:] = renumber_looks(layers, file.analysis.renumbered, kind)
        self._show_status(file)
        if file is self.file:
            if self.player:
                self.player.faces_at = self._faces_at()
                self.player.layers = copy_look(file.layers)
            self.panel.show_look(file.layers)
            self._faces_changed()
            self._update_state()

    # --- following a drawn box ---

    def _stop_follow(self) -> None:
        follower, self.follower = self.follower, None
        if follower:
            follower.stop_soon()

    def _follow(self, box) -> None:
        self.follower = FollowWorker(self.file.path, self.file.analysis, self.time, box, self.draw_kind)
        self.follower.ready.connect(self._on_followed)
        self.follower.failed.connect(self._on_follow_failed)
        self._update_state(info=False)
        self._say("Following the box through the video...")
        self.follower.start()

    def _on_follow_failed(self, text: str) -> None:
        if self.follower and self.sender() is self.follower:
            self.follower = None
            self._update_state(info=False)
            self._say(f"The box could not be followed: {text}", look="warn")

    def _on_followed(self, faces: dict, thumb) -> None:
        if not self.follower or self.sender() is not self.follower:
            return
        self.follower.wait()
        self.follower = None
        analysis = self.file.analysis
        self._remember()
        person = analysis.add_drawn(faces, thumb)
        self._faces_changed()
        self._choose([person.number])
        self._update_state(info=False)
        start, end = clock(analysis.times[person.first]), clock(analysis.times[person.last])
        self._say(f"The box is followed from {start} to {end}. Check it with Play, and draw again where it stops.")
