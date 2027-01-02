"""The live camera: pictures come in, are searched, covered and sent on.

Everything that leaves runs a little late. That is what makes it safe: covers are
placed with what was found before *and after* each picture, so a face is covered
before it is fully in view. The rule is that no picture goes out until one that is
just as new has been searched. If the search is slow, the picture waits. If the
search stops, or anything else goes wrong, a plain card is sent instead.

Uncovered pictures exist only in memory, for as long as the delay.
"""
from __future__ import annotations

import threading
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field, replace
from time import monotonic
from typing import Callable, Protocol

import cv2
import numpy as np

from .body import BodyDetector
from .camera import Camera
from .detector import Face, FaceDetector, iou, same_face
from .effects import Layer, apply_layers, wants_body, wants_faces
from .report import note

DELAYS = {0.4: "Short", 0.8: "Normal", 1.5: "Long"}  # seconds
LEAD = 0.5  # a cover is there this long before a face is first seen
HOLD = 0.8  # and stays this long after it was last seen
FASTEST = 10.0  # face sizes a second. What moves faster counts as someone else
STUCK = 3.0  # the search has not finished for this long: send the card
MOST_WAITING = 120  # pictures
LONGEST = 1280  # pictures are searched at this size
CARD_COLOR = (18, 17, 16)


class Output(Protocol):
    """Somewhere the covered picture goes. Called from the thread that makes the pictures."""

    def send(self, picture: np.ndarray, time: float) -> None: ...

    def close(self) -> None: ...


@dataclass
class _Track:
    """One face, over the last few seconds."""

    person: int
    seen: list[tuple[float, Face]] = field(default_factory=list)
    others: np.ndarray = field(default_factory=lambda: np.zeros(2))  # how other faces moved when this one came

    @property
    def speed(self) -> np.ndarray | None:
        """In picture dots per second, or None for a face that was seen only once."""
        if len(self.seen) < 2:
            return None
        (t0, one), (t1, other) = self.seen[-2:]
        return np.subtract(other.centre, one.centre) / max(1e-3, t1 - t0)

    def expected(self, time: float, others: np.ndarray) -> Face:
        """`others` is how the other faces move. When the camera turns, all move alike."""
        last_time, last = self.seen[-1]
        dx, dy = (others if self.speed is None else self.speed) * min(HOLD, time - last_time)
        return replace(last, x=last.x + float(dx), y=last.y + float(dy))


def _apart(a: Face, b: Face) -> float:
    """How many face sizes lie between them."""
    return float(np.hypot(*np.subtract(a.centre, b.centre))) / max(a.box_w, a.box_h, b.box_w, b.box_h)


def _near(a: Face, b: Face, most: float = 0.7) -> bool:
    return iou(a, b) > 0.15 or same_face(a, b) or _apart(a, b) < most


def _grown(face: Face, k: float) -> Face:
    cx, cy = face.centre
    middle = np.array([cx, cy], np.float32)
    return replace(
        face, x=cx - face.w * k / 2, y=cy - face.h * k / 2, w=face.w * k, h=face.h * k,
        points=(face.points - middle) * k + middle, box_w=face.box_w * k, box_h=face.box_h * k,
    )


def _between(a: Face, b: Face, k: float) -> Face:
    """Part `k` of the way from a to b."""
    mix = lambda name: getattr(a, name) * (1 - k) + getattr(b, name) * k  # noqa: E731
    near = b if k > 0.5 else a
    return replace(
        near, points=a.points * (1 - k) + b.points * k, unsure=a.unsure or b.unsure,
        **{name: mix(name) for name in ("x", "y", "w", "h", "box_w", "box_h")},
    )


class Finds:
    """What one kind of search found, and where covers belong at any moment."""

    def __init__(self):
        self._tracks: list[_Track] = []
        self._next = 0
        self._times: list[float] = []  # of the pictures that were searched

    @property
    def since(self) -> float:
        """Pictures from before this were never searched."""
        return self._times[0] if self._times else float("inf")

    @property
    def until(self) -> float:
        return self._times[-1] if self._times else -1.0

    @property
    def ready(self) -> float:
        """Two searches have looked past everything up to this moment. With two, it is
        known where a new face came from, and covers can follow it back to there."""
        return self._times[-2] if len(self._times) > 1 else -1.0

    def add(self, time: float, faces: list[Face]) -> None:
        # On a slow PC there can be more than HOLD between two searches.
        longest = max(HOLD, 2 * (time - self.until)) if self._times else HOLD
        tracks = [t for t in self._tracks if time - t.seen[-1][0] <= longest]
        free = list(faces)
        speeds = [track.speed for track in tracks if track.speed is not None]
        together = np.median(speeds, axis=0) if speeds else np.zeros(2)
        places = [track.expected(time, together) for track in tracks]
        pairs = sorted(
            (float(np.hypot(*np.subtract(places[i].centre, f.centre))), i, j)
            for i, t in enumerate(tracks) for j, f in enumerate(free)
            if t.seen[-1][1].kind == f.kind and (_near(places[i], f) or _near(t.seen[-1][1], f, 0.7 + FASTEST * min(0.3, time - t.seen[-1][0])))
        )
        used_tracks, used_faces = set(), set()
        for _, i, j in pairs:
            if i not in used_tracks and j not in used_faces:
                used_tracks.add(i)
                used_faces.add(j)
                tracks[i].seen.append((time, replace(free[j], person=tracks[i].person)))
        for j, face in enumerate(free):
            if j not in used_faces:
                self._tracks.append(_Track(self._next, [(time, replace(face, person=self._next))], together))
                self._next += 1
        self._times.append(time)

    def at(self, time: float, width: int, height: int) -> list[Face]:
        """Covers for a picture between two searches must suit both of them."""
        i = bisect_right(self._times, time)
        last = self._times[i - 1] if i else -1.0
        coming = self._times[i] if i < len(self._times) else float("inf")
        covers = []
        for track in self._tracks:
            before = next(((t, f) for t, f in reversed(track.seen) if t <= time), None)
            after = next(((t, f) for t, f in track.seen if t > time), None)
            if before and after:
                cover, near = _between(
                    before[1], after[1], (time - before[0]) / (after[0] - before[0])), [before[1], after[1]]
                if _apart(before[1], after[1]) > 1:
                    covers += near  # a jump this large could also be two people
            elif after and (after[0] - time <= LEAD or after[0] == coming):
                cover, near = self._on_its_way(track, track.seen[:2], after, after[0] - time, True), [after[1]]
            elif before and (time - before[0] <= HOLD or before[0] == last):
                cover, near = self._on_its_way(track, track.seen[-2:], before, time - before[0], False), [before[1]]
            else:
                continue
            covers += [cover, *self._at_the_edge(cover, near, width, height)]
        return covers

    @staticmethod
    def _on_its_way(track: _Track, two: list[tuple[float, Face]], nearest: tuple[float, Face], away: float,
                    coming: bool) -> Face:
        """Where a face must be just before it is first seen, or after it is lost."""
        face = _grown(nearest[1], 1.0 + 0.6 * min(LEAD, away))
        speed = track.others
        if len(two) == 2:
            (t0, one), (t1, other) = two
            speed = np.subtract(other.centre, one.centre) / (t1 - t0)
        dx, dy = (speed * (-min(HOLD, away) if coming else min(HOLD, away))).tolist()
        return replace(face, x=face.x + dx, y=face.y + dy, points=face.points + np.float32([dx, dy]))

    @staticmethod
    def _at_the_edge(cover: Face, near: list[Face], width: int, height: int) -> list[Face]:
        """Of a face that is partly out of the picture only a part was found, so its
        cover is pushed to that edge as well."""
        close = 0.6 * max(cover.box_w, cover.box_h)
        x = 0.0 if any(f.x < close for f in near) else width - cover.w if any(
            f.x + f.w > width - close for f in near) else cover.x
        y = 0.0 if any(f.y < close for f in near) else height - cover.h if any(
            f.y + f.h > height - close for f in near) else cover.y
        if (x, y) == (cover.x, cover.y):
            return []
        return [replace(cover, x=x, y=y, points=cover.points + np.float32([x - cover.x, y - cover.y]))]

    def forget(self, before: float) -> None:
        for track in self._tracks:
            while len(track.seen) > 2 and track.seen[1][0] < before:
                track.seen.pop(0)
        self._tracks = [t for t in self._tracks if t.seen[-1][0] >= before or t.seen[-1][0] == self.until]
        while len(self._times) > 2 and self._times[1] < before:
            self._times.pop(0)


@dataclass
class State:
    """What the window shows about the live picture."""

    camera: str = "off"  # off, starting, on, lost
    problem: str = ""
    hidden: str = ""  # why the card is sent: user, no face, waiting, problem
    faces: int = 0
    delay: float = 0.0  # how late the picture is now
    slow: bool = False  # later than asked for, because the search needs longer
    fps: float = 0.0


def card(width: int, height: int, text: str = "Hidden for privacy") -> np.ndarray:
    """The plain picture that is sent when nothing may be shown."""
    picture = np.full((height, width, 3), CARD_COLOR, np.uint8)
    size = height / 480
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, size, max(1, round(size * 1.5)))
    cv2.putText(picture, text, ((width - w) // 2, (height + h) // 2), cv2.FONT_HERSHEY_DUPLEX, size,
                (190, 190, 190), max(1, round(size * 1.5)), cv2.LINE_AA)
    return picture


class Live:
    """Runs until `stop`. All settings can change while it runs."""

    def __init__(
        self, open_camera: Callable[[], Camera], layers: list[Layer], delay: float = 0.8, threshold: float = 0.6,
        hide_without_face: bool = True, mirror: bool = False, fps: int = 30,
        make_detector: Callable[[str, float], object] | None = None,
    ):
        self._open_camera, self._make_detector = open_camera, make_detector or self._detector
        self._layers = [replace(layer) for layer in layers]
        self.delay, self.threshold, self.fps = delay, threshold, fps
        self.hide_without_face, self.mirror = hide_without_face, mirror
        self.hide_all = False
        self._outdated = False
        self.outputs: dict[str, Output] = {}
        self.failed_outputs: dict[str, str] = {}  # name -> what went wrong. The window empties it
        self.state = State()
        self._lock = threading.Lock()
        self._new = threading.Condition(self._lock)
        self._frames: deque[tuple[float, np.ndarray]] = deque()
        self._finds = {"face": Finds(), "body": Finds()}
        self._stop = threading.Event()
        self._size = (1280, 720)
        self._threads = [
            threading.Thread(target=self._guard, args=(work, *more), name=name, daemon=True)
            for name, work, *more in (
                ("camera", self._capture), ("search faces", self._search, "face"),
                ("search body parts", self._search, "body"), ("live picture", self._send),
            )
        ]

    # --- called by the window ---

    def start(self) -> None:
        self.state.camera = "starting"
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Turn the camera off. Waits until it is, and until recordings are complete."""
        self._stop.set()
        with self._new:
            self._new.notify_all()
        for thread in self._threads:
            if thread.is_alive():
                thread.join(10)
        with self._lock:
            self._frames.clear()
            outputs, self.outputs = self.outputs, {}
        for name, output in outputs.items():
            self._close(name, output)
        self.state.camera = "off"

    def set_layers(self, layers: list[Layer]) -> None:
        with self._lock:
            for kind, wanted in (("face", wants_faces), ("body", wants_body)):
                if wanted(layers) and not wanted(self._layers):
                    self._finds[kind] = Finds()  # older pictures were not searched for this,
                    self._outdated = True  # and neither was the one that is shown now
            self._layers = [replace(layer) for layer in layers]

    def add_output(self, name: str, output: Output) -> None:
        with self._lock:
            self.outputs[name] = output

    def remove_output(self, name: str) -> None:
        with self._lock:
            output = self.outputs.pop(name, None)
        if output:
            self._close(name, output)

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of what is sent."""
        return self._size

    # --- threads ---

    def _close(self, name: str, output: Output) -> None:
        try:
            output.close()
        except Exception as error:
            note(f"live {name} did not close well: {error}")
            self.failed_outputs[name] = str(error)

    def _guard(self, work, *arguments) -> None:
        try:
            work(*arguments)
        except Exception as error:
            note(f"live: {threading.current_thread().name} stopped: {type(error).__name__}: {error}")
            self.state.problem = str(error) or type(error).__name__
            self.state.camera = "lost" if self.state.camera != "off" else "off"

    @staticmethod
    def _detector(kind: str, threshold: float):
        if kind == "face":
            return FaceDetector(threshold, light=True)
        return BodyDetector(threshold, light=True)

    def _kinds(self) -> list[str]:
        return [kind for kind, wanted in (("face", wants_faces), ("body", wants_body)) if wanted(self._layers)]

    def _capture(self) -> None:
        shape = None
        while not self._stop.is_set():
            camera = None
            try:
                camera = self._open_camera()
                self.state.problem = ""
                for time, picture in camera.pictures(self._stop):
                    height, width = picture.shape[0] // 2 * 2, picture.shape[1] // 2 * 2  # videos need even sizes
                    picture = picture[:height, :width]
                    mirrored = self.mirror
                    if mirrored:  # before the covers, so that words on them stay readable
                        picture = picture[:, ::-1].copy()
                    with self._new:
                        if (width, height, mirrored) != shape:
                            shape = (width, height, mirrored)
                            self._frames.clear()  # covers belong to the old size
                            self._finds = {"face": Finds(), "body": Finds()}
                            self._size = (width, height)
                        self._frames.append((time, picture))
                        # The sender takes pictures out. If it cannot, do not fill the memory.
                        while len(self._frames) > MOST_WAITING:
                            self._frames.popleft()
                        self._new.notify_all()
                    if self.state.camera != "on":
                        self.state.camera = "on"
                        note(f"camera on, {width}x{height}")
                problem = "The camera stopped sending pictures."
            except Exception as error:
                problem = str(error) or type(error).__name__
            finally:
                if camera:
                    camera.close()
            if self._stop.is_set():
                return
            if self.state.camera != "lost":
                note(f"camera lost: {problem}")
            self.state.camera, self.state.problem = "lost", problem
            self._stop.wait(1.5)  # it may be plugged in again

    def _search(self, kind: str) -> None:
        detector = made_for = None
        last = -1.0
        while not self._stop.is_set():
            with self._new:
                ready = lambda: self._frames and self._frames[-1][0] > last and kind in self._kinds()  # noqa: E731
                if not self._new.wait_for(lambda: self._stop.is_set() or ready(), 0.5):
                    continue
                if self._stop.is_set():
                    return
                time, picture = self._frames[-1]
                finds = self._finds[kind]
            if made_for != self.threshold:
                detector, made_for = self._make_detector(kind, self.threshold), self.threshold
            small = min(1.0, LONGEST / max(picture.shape[:2]))
            if small < 1:
                picture = cv2.resize(picture, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
            found = [face.scaled(1 / small) for face in detector.detect_video(picture)]
            with self._new:
                if finds is self._finds[kind]:  # else it belongs to an older setting
                    finds.add(time, found)
            last = time

    def _send(self) -> None:
        tick = 1 / self.fps
        due = monotonic()
        shown, picture, started, sent = -1.0, None, monotonic(), deque(maxlen=self.fps)
        while not self._stop.is_set():
            due = max(due + tick, monotonic() - tick)
            if self._stop.wait(max(0.0, due - monotonic())):
                return
            now = monotonic()
            frame, faces, layers, why = self._next(now, now - max(shown, started))
            if frame is not None:
                shown, pixels = frame
                self.state.delay = now - shown
                self.state.slow = self.state.delay > self.delay + 0.35
                sent.append(now)
            if frame is not None:
                self.state.faces = len({(f.kind == 'face', f.person) for f in faces})
            if self._outdated:
                self._outdated, picture = False, None
            if why:
                picture = card(*self._size)
            elif frame is not None:
                try:
                    picture = apply_layers(pixels, faces, layers, shown)
                except Exception as error:  # for example the user's own image is gone
                    note(f"live picture could not be covered: {type(error).__name__}: {error}")
                    self.state.problem = str(error)
                    picture, why = card(*self._size), "problem"
            elif self.state.hidden or picture is None:
                # Nothing newer than the card yet.
                picture, why = card(*self._size), self.state.hidden or "waiting"
            self.state.hidden = why
            self.state.fps = (len(sent) - 1) / (sent[-1] - sent[0]) if len(sent) > 1 and now - sent[-1] < 1 else 0.0
            for name, output in list(self.outputs.items()):
                try:
                    output.send(picture, now)
                except Exception as error:
                    note(f"live {name} stopped: {type(error).__name__}: {error}")
                    self.failed_outputs[name] = str(error) or type(error).__name__
                    self.remove_output(name)

    def _next(self, now: float, silent: float):
        """The newest picture that may be shown now, with its covers, or why there is none."""
        with self._lock:
            layers, kinds = self._layers, self._kinds()
            limit = now - self.delay
            for kind in kinds:
                limit = min(limit, self._finds[kind].ready)
            frame = None
            while self._frames and self._frames[0][0] <= limit:
                frame = self._frames.popleft()
            too_new = frame is not None and any(frame[0] < self._finds[kind].since for kind in kinds)
            faces = [face for kind in kinds for face in self._finds[kind].at(frame[0], *self._size)] if frame else []
            if frame:
                for finds in self._finds.values():
                    finds.forget(frame[0] - HOLD)
        if self.hide_all:
            return frame, faces, layers, "user"
        if too_new or (frame is None and silent > STUCK):
            return None, faces, layers, "waiting"
        if frame and self.hide_without_face and "face" in kinds and not any(f.kind == "face" for f in faces):
            return frame, faces, layers, "no face"
        return frame, faces, layers, ""
