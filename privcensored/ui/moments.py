"""The part of the main window for single moments of a video: covering only a
part, the moments to check, diamonds, and joining two lanes of one person."""
from __future__ import annotations

from PySide6.QtWidgets import QMenu

from ..effects import join_looks
from ..tracking import Check
from .model import clock


class Moments:
    """`part` is chosen in a lane: (who, start, end). `check` is set too if it is
    a moment to check. `key` is a chosen diamond: (who, when)."""

    part: tuple[int, float, float] | None = None
    check: Check | None = None
    key: tuple[int, float] | None = None
    open_checks: list[Check] = []  # of the open video
    told: Check | None = None  # whose reason is shown under the picture

    def _connect_moments(self) -> None:
        lanes, tools = self.lanes, self.who.tools
        lanes.part_chosen.connect(self._choose_part)
        lanes.check_chosen.connect(self._choose_check)
        lanes.key_chosen.connect(self._choose_key)
        lanes.end_moved.connect(self._move_end)
        tools["cover"].clicked.connect(lambda: self._answer(True))
        tools["visible"].clicked.connect(lambda: self._answer(False))
        tools["checked"].clicked.connect(self._mark_checked)
        tools["key"].clicked.connect(self._remove_key)
        tools["join"].clicked.connect(self._join_clicked)
        tools["clear"].clicked.connect(self._clear_marks)
        self.who.next.clicked.connect(self._next_check)

    def _name(self, person: int) -> str:
        return next((card.name for card in self.found.cards if card.person == person), "")

    # --- what is chosen ---

    def _clear_marks(self) -> None:
        self.part = self.check = self.key = None
        self._show_tools()

    def _choose_part(self, person: int, start: float, end: float) -> None:
        self.part, self.check, self.key = (person, start, end), None, None
        self._show_tools()

    def _choose_check(self, person: int, start: float) -> None:
        self.check = next((c for c in self.open_checks if c.person == person and c.start == start), None)
        self.key = None
        self.part = (person, self.check.start, self.check.end) if self.check else None
        self._show_tools()

    def _choose_key(self, person: int, time: float) -> None:
        self.part, self.check, self.key = None, None, (person, time)
        self._show_tools()

    def _show_tools(self) -> None:
        """The buttons over the lanes. Without a choice there are none."""
        text, tools, join = "", (), ""
        if self.reader and self.file.ready and not self.follower:
            if self.key:
                text, tools = f"{self._name(self.key[0])}, moved by hand at {clock(self.key[1], True)}", ("key", "clear")
            elif self.part:
                person, start, end = self.part
                text = f"{self._name(person)}, {clock(start, True)} to {clock(end, True)}"
                tools = ("cover", "visible", "clear")
                if self.check:
                    tools = ("cover", "visible", "checked", "clear")
                    if self._hint():
                        tools, join = ("cover", "visible", "checked", "join", "clear"), self._name(self.check.other)
            elif len(self.chosen) == 2:
                text = " and ".join(self._name(person) for person in self.chosen)
                if self.file.analysis.can_join(*self.chosen):
                    tools, join = ("join",), self._name(max(self.chosen))
                    text = self._name(min(self.chosen))
            elif len(self.chosen) == 1:
                text = f"{self._name(self.chosen[0])}: drag along the lane to choose only a part."
                if len(self.found.cards) > 1:
                    tools = ("join",)
        self.lanes.mark(self.part, self.key)
        self.who.show_tools(text, tools, join)

    def _hint(self) -> bool:
        """Does the app think that this person goes on as someone else?"""
        check = self.check
        return check is not None and check.other is not None and self.file.analysis.can_join(check.person, check.other)

    # --- a part of the video ---

    def _answer(self, cover: bool) -> None:
        """Cover the chosen part, or leave it visible. For a moment to check this is the answer."""
        if not self.part or not self._can_edit():
            return
        person, start, end = self.part
        self._remember()
        analysis = self.file.analysis
        if self.check:
            analysis.mark_checked(person, self.check.start)
        analysis.set_part(person, start, end, cover)
        was_check, name = self.check is not None, self._name(person)
        if was_check:
            self._clear_marks()
        self._faces_changed()
        card = next((card for card in self.found.cards if card.person == person), None)
        if cover and card and card.state == "visible":
            self._say_opacity()
            return
        text = f"{name} is {'covered' if cover else 'visible'} from {clock(start, True)} to {clock(end, True)}."
        self._say(text + (self._still_open() if was_check else ""))

    def _still_open(self) -> str:
        count = len(self.open_checks)
        return f" {count} more to check. Press N." if count else " All moments are checked."

    def _move_end(self, person: int, part_start: float, side: str, time: float) -> None:
        if not self._can_edit() or not self._knows(person):
            return
        self._remember()
        new = self.file.analysis.move_end(person, part_start, side, time)
        self.part = self.check = None
        self._faces_changed()
        if new is not None:
            self._say(f"The cover of {self._name(person)} now {'starts' if side == 'start' else 'ends'} "
                      f"at {clock(new, True)}.")

    def _part_by_key(self, end: bool) -> None:
        """[ and ]: a part starts or ends at the playhead."""
        if not self.reader or self.preview.selected < 0 or not self._can_edit():
            self._say("Choose someone first, in the picture or in the list.")
            return
        person, now = self.preview.selected, self.time
        start, stop = self.part[1:] if self.part and self.part[0] == person else (0.0, self.reader.duration)
        if end:
            times = self.file.analysis.times
            after = self.file.analysis.index_at(now) + 1
            now = times[after] if after < len(times) else self.reader.duration
            start, stop = start if start < now else 0.0, now
        else:
            start, stop = now, stop if stop > now else self.reader.duration
        self._choose_part(person, start, stop)

    # --- moments to check ---

    def _check_here(self) -> Check | None:
        """The open moment at the playhead, of the chosen person if there are more."""
        here = [check for check in self.open_checks if check.start - 1e-3 <= self.time < check.end]
        return next((check for check in here if check.person in self.chosen), here[0] if here else None)

    def _next_check(self) -> None:
        if not self.reader:
            return
        checks = self.open_checks
        if not checks:
            self._say("There is nothing to check here." if not self.file.missing else
                      "The search is not finished yet.")
            return
        if self.check:
            now = self.check.start, self.check.person
            later = [check for check in checks if (check.start, check.person) > now]
        else:
            later = [check for check in checks if check.end > self.time]
        self._go_to_check((later or checks)[0])

    def _go_to_check(self, check: Check) -> None:
        self._stop_player()
        self.resume = self.ended = False
        self._choose([check.person])
        self._choose_check(check.person, check.start)
        self._show_video_frame(check.start)

    def _mark_checked(self) -> None:
        check = self.check or (self._check_here() if self.reader else None)
        if not check:
            if self.reader:
                self._say("Press N first, to go to a moment to check.")
            return
        self._remember()
        self.file.analysis.mark_checked(check.person, check.start)
        self._clear_marks()
        self._faces_changed()
        self._say(f"Marked as checked.{self._still_open()}")

    def _tell_check(self) -> None:
        """While playing, show the reason as long as the playhead is in such a moment."""
        here = self._check_here()
        if here != self.told:
            if here:
                self._say_check(here)
            else:
                self._say("Playing the preview without sound. The export keeps the sound.")
            self.told = here

    def _say_check(self, check: Check) -> None:
        self._say(f"?  {self._name(check.person)}: {check.reason}", look="check")

    # --- diamonds ---

    def _remove_key(self) -> None:
        if self.key and self._knows(self.key[0]):
            self._remember()
            self.file.analysis.remove_key(*self.key)
            self._clear_marks()
            self._faces_changed()

    # --- one person in two lanes ---

    def _join_clicked(self) -> None:
        if self._hint():
            self._join(self.check.person, self.check.other)
        elif len(self.chosen) == 2:
            self._join(*self.chosen)
        elif len(self.chosen) == 1:
            person, menu = self.chosen[0], QMenu(self)
            for card in self.found.cards:
                if self.file.analysis.can_join(person, card.person):
                    menu.addAction(card.name).setData(card.person)
            if menu.isEmpty():
                menu.addAction("Everyone else is in the picture at the same time").setEnabled(False)
            place = self.who.tools["join"]
            picked = menu.exec(place.mapToGlobal(place.rect().bottomLeft()))
            if picked and picked.data() is not None:
                self._join(person, picked.data())

    def _join(self, one: int, two: int) -> None:
        file, names = self.file, sorted((one, two))
        if not file.analysis.can_join(one, two):
            self._say("Both are in the picture at the same moment, so they are two people.")
            return
        first, second = (self._name(person) for person in names)
        self._remember()
        file.analysis.join_people(one, two)
        looks = join_looks(file.layers, one, two)
        changed = looks != file.layers
        file.layers[:] = looks
        self._choose([names[0]])
        if changed:
            self.panel.show_look(file.layers)
            self._look_changed()
        self._faces_changed()
        self._say(f"{first} and {second} are one person now. Undo makes them two again.")
