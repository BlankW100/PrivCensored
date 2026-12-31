"""The part of the main window that moves through a video and plays it."""
from __future__ import annotations

from ..effects import is_covered
from .model import copy_look
from .player import Player

SKIP_SECONDS = 5
AT_END = 0.1  # seconds before the end where Play starts from the beginning


class Playback:
    """`time` is the frame on screen. `target` is where the user wants to go,
    until the picture there was read."""

    def _seek(self, time: float) -> None:
        """Go there. The picture follows a moment later, so dragging stays smooth."""
        if not self.reader:
            return
        if self.player:
            self.resume = True
            self._stop_player()
        self.ended = False
        self.target = min(max(0.0, time), self.reader.duration)
        self._show_time(self.target)
        if not self.seek_timer.isActive():  # keep showing pictures during a drag
            self.seek_timer.start()

    def _drag_started(self) -> None:
        if self.player:
            self.resume = True
            self._stop_player()

    def _drag_ended(self) -> None:
        self.seek_timer.start()

    def _skip(self, seconds: float) -> None:
        self._seek((self.time if self.target is None else self.target) + seconds)

    def _step(self, way: int) -> None:
        """One frame back or forward."""
        if not self.reader:
            return
        self._stop_player()
        self.resume = self.ended = False
        if self.target is not None:
            self._show_video_frame(self.target)
        # A little later than this frame is the next one, whatever the frame rate.
        self._show_video_frame(self.time + 0.002 if way > 0 else self._frame_before(self.time))

    def _frame_before(self, now: float) -> float:
        for back in (0.2, 2.0, now):
            found = None
            for time, _picture in self.reader.play_from(max(0.0, now - back)):
                if time >= now - 0.001:
                    break
                found = time
            if found is not None:
                return found
        return 0.0

    def _go_to(self, index: int) -> None:
        """Show one frame of the open video."""
        self._stop_player()
        self.resume = self.ended = False
        self._show_video_frame(self.file.analysis.times[index])

    def _arrive(self) -> None:
        """The user stopped moving for a moment, or is still dragging."""
        if self.resume and not self.lanes.held:
            self.resume = False
            self._play_or_pause()
        elif self.target is not None:
            self._show_video_frame(self.target)

    def _show_video_frame(self, time: float) -> None:
        if not self.reader:
            return
        self.time, self.target = time, None
        try:
            pixels = self.reader.frame_at(time)
        except Exception as error:
            self._say(f"This part of the video could not be read: {error}", look="warn")
            return
        self.time = self.reader.position  # the exact frame that is shown
        self._set_frame(pixels, self._find_in_frame(pixels))
        self._show_time(self.time)
        self._render()
        self._update_info()

    def _show_time(self, time: float) -> None:
        self.transport.clock.show_time(time)
        self.lanes.show_time(time)

    def _speed_changed(self, _index: int) -> None:
        if self.player:
            self.player.speed = self.transport.speed.currentData()

    def _play_or_pause(self) -> None:
        if self.player:
            self._stop_player()
            self.resume = False
            self._show_video_frame(self.time)
            return
        if not self.reader or self.worker:
            return
        start = self.time if self.target is None else self.target
        if self.ended or start >= self.reader.duration - AT_END:
            start = 0.0
        self.target, self.ended = None, False
        self.glitch_timer.stop()
        self.player = Player(self.file.path, start, copy_look(self.file.layers), self.file.threshold,
                             self._faces_at(), self.transport.speed.currentData())
        self.player.show_original = self.transport.before.isChecked()
        self.player.frame_ready.connect(self._on_play_frame)
        self.player.failed.connect(lambda text: self._say(f"Playback stopped: {text}", look="warn"))
        self.player.finished.connect(self._on_play_end)
        self.transport.show_playing(True)
        self.told = None
        self._say("Playing the preview without sound. The export keeps the sound.")
        self.player.start()

    def _faces_at(self):
        """For playback: tracked faces, or None to search while playing."""
        if self.file.analysis and "face" not in self.file.missing:
            return self.file.analysis.faces_at
        return None if self.file.missing else lambda _time: []

    def _on_play_frame(self, picture, time: float, faces: list) -> None:
        if not self.player or self.sender() is not self.player:
            return
        self.time = time
        self.preview.bare = {f.person for f in faces if not is_covered(f, self.player.layers)}
        self.preview.set_frame(picture, faces, [], False)
        self._show_time(time)
        self._tell_check()
        self.player.shown()

    def _on_play_end(self) -> None:
        player = self.player
        if player is None or self.sender() is not player:
            return
        self.player = None
        self.transport.show_playing(False)
        if player.at_end:  # the last picture can be edited, and Play starts again
            self._show_video_frame(self.time)
            self.ended = True
        else:
            self._render()

    def _stop_player(self) -> None:
        player, self.player = self.player, None
        if player:
            player.stop()
            self.transport.show_playing(False)
