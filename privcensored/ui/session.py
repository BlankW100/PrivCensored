"""The part of the main window that keeps the work for recovery after a crash."""
from __future__ import annotations

import zlib
from copy import copy
from pathlib import Path

from .. import recovery
from ..effects import Layer
from ..report import note
from .model import MediaFile
from .recovery_worker import Saved, choices_of, stamp_of


class Session:
    def _changed(self) -> None:
        """Something worth keeping changed. Saved a moment later, in the background."""
        if self.saver and not self.save_timer.isActive():
            self.save_timer.start()

    def _save_session(self) -> None:
        files, results = [], {}
        for file in self.media:
            name = None
            if file.analysis:
                drawn = tuple(p.number for p in file.analysis.people if p.drawn)
                kinds = tuple(sorted(file.analysis.searched))
                name = f"video-{zlib.crc32(repr((str(file.path), id(file.analysis), drawn, kinds)).encode()):08x}"
                results[name] = copy(file.analysis)
            files.append(Saved(
                file.path, stamp_of(file.path), [layer.to_dict() for layer in file.layers], file.sensitivity,
                list(file.faces), file.done, name,
                name and choices_of(file.analysis),
            ))
        self.saver.ask([(files, self.files.currentRow(), results)])

    def bring_back(self) -> bool:
        """After a crash: open the same files with everything that was found."""
        state = recovery.vault() and recovery.vault().read("session")
        if not state or not state[0]:
            return False
        saved, row = state
        wanted = []
        for old in saved:
            if not old.path.is_file():
                continue
            file = MediaFile(old.path, [Layer.from_dict(d) for d in old.layers], old.sensitivity)
            if stamp_of(old.path) == old.stamp:  # else it changed and has to be searched again
                file.faces, file.done = old.faces, old.done
                people = [(face.person, 0.0, face) for face in file.faces]
                if old.analysis and (analysis := recovery.vault().read(old.analysis)):
                    file.analysis = analysis
                    analysis.restore(old.choices)
                    people = [(p.number, analysis.times[p.best], p.faces[p.best])
                              for one in analysis.people for p in one.whole or (one,)]
                if people:
                    wanted.append((file.path, people))
            self.media.append(file)
            self.files.blockSignals(True)  # opened below, when all are there
            self.files.add(file.path)
            self.files.blockSignals(False)
            self._show_status(file)
        if not self.media:
            return False
        self.thumbs.ask(wanted)
        self.files.setCurrentRow(min(max(row, 0), len(self.media) - 1))
        self._search_next()
        self._update_state()
        note(f"brought back {len(self.media)} files")
        return True

    def _on_thumbs_made(self, path: Path, thumbs: dict) -> None:
        file = self._file_for(path)
        if not file:
            return
        if file.analysis:
            for person in [one for p in file.analysis.people for one in (p, *p.whole)]:
                if person.thumb is None:
                    person.thumb = thumbs.get(person.number)
        else:
            file.thumbs = {**thumbs, **file.thumbs}
        if file is self.file:
            self._show_people()
