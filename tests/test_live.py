"""The live camera: nothing may go out uncovered, whatever the speed of the PC.

There is no real camera here. A pretend one plays pictures in which a "face" is a red
square, and a pretend search finds red squares, so every picture that comes out can be
checked for red.
"""
import threading
import time
from dataclasses import replace
from pathlib import Path

import av
import numpy as np
import pytest

from privcensored import live as live_module
from privcensored.detector import Face
from privcensored.effects import Layer
from privcensored.live import Finds, Live, card
from privcensored.outputs import ObsCamera, Recorder, _nv12

RED, SIDE = (0, 0, 255), 40
COVER = [Layer(effect="cover", color="#00ff00")]


def scene(where=None, width=320, height=240):
    picture = np.full((height, width, 3), 90, np.uint8)
    if where is not None:
        x, y = map(int, where)
        picture[max(0, y) : max(0, y + SIDE), max(0, x) : max(0, x + SIDE)] = RED
    return picture


def red(picture) -> int:
    return int(((picture[..., 2] > 200) & (picture[..., 1] < 60) & (picture[..., 0] < 60)).sum())


class PretendCamera:
    """`place(seconds)` says where the face is, None for nowhere."""

    def __init__(self, place, fps=30, last=1e9, size=(320, 240)):
        self.place, self.fps, self.last, self.size, self.closed = place, fps, last, size, False

    def pictures(self, stop):
        begin = time.monotonic()
        while not stop.wait(1 / self.fps):
            now = time.monotonic()
            if now - begin > self.last:
                return
            yield now, scene(self.place(now - begin), *self.size)

    def close(self):
        self.closed = True


class PretendSearch:
    def __init__(self, seconds=0.03):
        self.seconds, self.broken = seconds, False
        self.chance = np.random.default_rng(1)

    def detect_video(self, picture):
        time.sleep(self.seconds * self.chance.uniform(0.5, 2.5))  # never equally fast
        while self.broken:
            time.sleep(0.01)
        rows, columns = np.where((picture[..., 2] > 200) & (picture[..., 1] < 60))
        if len(rows) < 100:  # like a real one, it does not see a face that is nearly out of view
            return []
        x, y = columns.min(), rows.min()
        return [replace(Face.from_box(float(x), float(y), float(columns.max() - x + 1), float(rows.max() - y + 1)), manual=False)]


class Keep:
    def __init__(self):
        self.pictures, self.closed = [], False

    def send(self, picture, time):
        self.pictures.append(picture.copy())

    def close(self):
        self.closed = True


def run(place, seconds=2.0, search=0.03, during=lambda live: None, camera=None, **settings):
    keep = Keep()
    settings = {"layers": COVER, "delay": 0.4, "hide_without_face": False, **settings}
    live = Live(camera or (lambda: PretendCamera(place)), make_detector=lambda kind, least: PretendSearch(search), **settings)
    live.add_output("keep", keep)
    live.start()
    during(live)
    time.sleep(seconds)
    state = replace(live.state)
    live.stop()
    return keep.pictures, state, live


def is_card(picture) -> bool:
    return bool((picture[:10] == np.array(live_module.CARD_COLOR)).all())


def sweep(t):
    """Comes in from the left, crosses the picture in a second, and is away for a while."""
    t = t % 1.6
    return (t * 360 - SIDE, 100) if t < 1.0 else None


def up_and_down(t):
    t = t % 1.6
    return (200 - t * 60, 240 - t * 300) if t < 1.0 else None


@pytest.mark.parametrize("path", [sweep, up_and_down])
@pytest.mark.parametrize("search", [0.01, 0.1, 0.3])
def test_a_moving_face_is_never_sent_uncovered(search, path):
    pictures, state, _ = run(path, seconds=4, search=search)
    shown = [p for p in pictures if not is_card(p)]
    assert len(shown) > 30 and any((p == (0, 255, 0)).all(-1).any() for p in shown)
    # What is less than the search itself can see may show at the edge.
    assert max(red(p) for p in shown) <= 200, [red(p) for p in shown if red(p)]


def test_a_face_that_was_there_before_the_first_search_is_not_sent():
    """Loading the search takes seconds, and pictures wait meanwhile."""
    def slow_start(kind, least):
        time.sleep(1.2)
        return PretendSearch(0.01)

    keep = Keep()
    live = Live(lambda: PretendCamera(lambda t: (100, 100) if t < 0.9 else (100, 100)), COVER, delay=0.4,
                hide_without_face=False, make_detector=slow_start)
    live.add_output("keep", keep)
    live.start()
    time.sleep(2.5)
    live.stop()
    assert is_card(keep.pictures[0]) and not is_card(keep.pictures[-1])
    assert all(red(p) == 0 for p in keep.pictures)


def test_a_search_that_hangs_sends_the_card(monkeypatch):
    monkeypatch.setattr(live_module, "STUCK", 1.0)
    search = PretendSearch(0.01)
    keep = Keep()
    live = Live(lambda: PretendCamera(lambda t: (t * 40, 100)), COVER, delay=0.4, hide_without_face=False,
                make_detector=lambda *_: search)
    live.add_output("keep", keep)
    live.start()
    time.sleep(1.0)
    search.broken = True
    time.sleep(2.0)
    assert is_card(keep.pictures[-1]) and live.state.hidden == "waiting"
    search.broken = False
    time.sleep(1.0)
    assert not is_card(keep.pictures[-1]), "it goes on by itself"
    live.stop()
    assert max(red(p) for p in keep.pictures) == 0, [(i, red(p)) for i, p in enumerate(keep.pictures) if red(p)]


def test_hide_everything_counts_at_once():
    keep = Keep()
    live = Live(lambda: PretendCamera(lambda t: (100, 100)), COVER, delay=0.4, make_detector=lambda *_: PretendSearch())
    live.add_output("keep", keep)
    live.start()
    time.sleep(1.0)
    assert not is_card(keep.pictures[-1])
    live.hide_all = True
    time.sleep(0.15)
    assert is_card(keep.pictures[-1]) and live.state.hidden == "user"
    live.hide_all = False
    time.sleep(0.3)
    assert not is_card(keep.pictures[-1])
    live.stop()


@pytest.mark.parametrize("hide", [True, False])
def test_what_happens_when_no_face_is_found(hide):
    pictures, state, _ = run(lambda t: None, seconds=1.2, hide_without_face=hide)
    assert is_card(pictures[-1]) == hide and state.hidden == ("no face" if hide else "")


def test_a_camera_that_is_unplugged_comes_back(monkeypatch):
    monkeypatch.setattr(live_module, "STUCK", 0.8)
    made = []

    def camera():
        made.append(PretendCamera(lambda t: (100, 100), last=0.8))
        if len(made) == 2:
            raise OSError("The camera could not be opened.")
        return made[-1]

    keep = Keep()
    live = Live(camera, COVER, delay=0.4, make_detector=lambda *_: PretendSearch(0.01))
    live.add_output("keep", keep)
    live.start()
    time.sleep(2.0)
    assert live.state.camera == "lost" and live.state.problem and is_card(keep.pictures[-1])
    for _ in range(40):
        time.sleep(0.1)
        if live.state.camera == "on" and not is_card(keep.pictures[-1]):
            break
    assert live.state.camera == "on" and made[0].closed
    live.stop()
    assert all(red(p) == 0 for p in keep.pictures)


def test_turning_faces_on_later_does_not_show_waiting_pictures():
    off = [Layer(region="body", effect="cover")]
    keep = Keep()
    live = Live(lambda: PretendCamera(lambda t: (100, 100)), off, delay=0.4, hide_without_face=False,
                make_detector=lambda kind, _: PretendSearch(0.02 if kind == "face" else 0.02))
    live.add_output("keep", keep)
    live.start()
    time.sleep(0.8)
    live.set_layers(COVER)
    time.sleep(0.1)
    count = len(keep.pictures)
    time.sleep(1.2)
    live.stop()
    assert all(red(p) == 0 for p in keep.pictures[count:])


def test_mirror_and_a_new_size_keep_covers_in_place():
    def during(live):
        time.sleep(0.8)
        live.mirror = True

    pictures, _, _ = run(lambda t: (40, 100), seconds=1.0, during=during)
    left, right = pictures[len(pictures) // 3], pictures[-1]
    green = lambda p: np.where((p == (0, 255, 0)).all(-1))[1].mean()
    assert green(left) < 120 and green(right) > 200 and all(red(p) == 0 for p in pictures)


def test_own_image_that_is_gone_sends_the_card(tmp_path):
    pictures, state, _ = run(lambda t: (100, 100), 1.2, layers=[Layer(effect="image", image_path=str(tmp_path / "no.png"))])
    assert is_card(pictures[-1]) and state.hidden == "problem" and state.problem


def test_an_output_that_fails_does_not_stop_the_others():
    class Broken(Keep):
        def send(self, picture, time):
            raise OSError("no space left")

    broken = Broken()
    pictures, _, live = run(lambda t: (100, 100), 1.2, during=lambda live: live.add_output("record", broken))
    assert live.failed_outputs == {"record": "no space left"} and broken.closed and len(pictures) > 20


def test_finds_between_slow_searches():
    """With two seconds between searches, a face found in one of them is covered all the way to the other."""
    finds, face = Finds(), Face.from_box(100, 100, 40, 40)
    for when, found in ((10, []), (12, [face]), (14, [])):
        finds.add(when, found)
    assert [len(finds.at(t, 320, 240)) for t in (10.1, 11, 12, 13, 13.9)] == [1] * 5 and finds.at(15, 320, 240) == []
    assert finds.since == 10 and finds.until == 14


# --- recording ------------------------------------------------------------------


def test_recording_can_be_played_and_leaves_nothing_else(tmp_path):
    recorder = Recorder(tmp_path / "new folder", (320, 240))
    for i in range(60):
        recorder.send(scene((i * 2, 100)), 5 + i / 30)
        time.sleep(0.002)
    recorder.close()
    with av.open(str(recorder.path)) as file:
        stream = file.streams.video[0]
        frames = list(file.decode(stream))
    assert len(frames) == 60 and abs(frames[-1].time - 59 / 30) < 0.02 and frames[0].width == 320
    assert list(recorder.path.parent.iterdir()) == [recorder.path]


def test_recording_survives_a_crash(tmp_path):
    recorder = Recorder(tmp_path, (320, 240))
    for i in range(200):
        recorder.send(scene((i, 100)), i / 30)
        time.sleep(0.004)
    time.sleep(0.5)
    part = next(tmp_path.iterdir())
    (tmp_path / "copy.mp4").write_bytes(part.read_bytes())  # as the disk is when the power goes
    with av.open(str(tmp_path / "copy.mp4")) as file:
        assert sum(1 for _ in file.decode(video=0)) > 60
    recorder.close()


def test_recording_without_a_picture_leaves_no_file(tmp_path):
    recorder = Recorder(tmp_path, (320, 240))
    recorder.close()
    assert recorder.path is None and not list(tmp_path.iterdir())


def test_recording_keeps_its_size(tmp_path):
    recorder = Recorder(tmp_path, (320, 240))
    recorder.send(scene(), 0.0)
    recorder.send(scene(width=640, height=360), 0.5)
    recorder.close()
    with av.open(str(recorder.path)) as file:
        assert {(f.width, f.height) for f in file.decode(video=0)} == {(320, 240)}


# --- virtual camera -------------------------------------------------------------


def test_obs_camera_memory():
    """Read it back the way the camera of OBS does."""
    import struct

    made = []
    camera = ObsCamera((64, 48), 30, memory=lambda length: made.append(Shared(length)) or made[0])
    picture = np.zeros((48, 64, 3), np.uint8)
    picture[:, 32:] = (255, 255, 255)
    for _ in range(4):
        camera.send(picture, 0.0)
    memory = bytes(made[0])
    write, read, state, *places = struct.unpack_from("<6I", memory)
    kind, width, height = struct.unpack_from("<3I", memory, 24)
    assert (write, read, state, kind, width, height) == (4, 4, 2, 0, 64, 48)
    assert struct.unpack_from("<Q", memory, 40)[0] == 333333 and all(p % 32 == 0 for p in places)
    start = places[read % 3]
    bright = np.frombuffer(memory, np.uint8, 64 * 48, start + 32).reshape(48, 64)
    assert bright[:, :30].max() < 20 and bright[:, 34:].min() > 230
    assert places[2] + 32 + 64 * 48 * 3 // 2 <= len(memory)


class Shared(bytearray):
    def close(self):
        pass


def test_nv12_colours():
    import cv2

    picture = np.zeros((48, 64, 3), np.uint8)
    picture[:] = (40, 120, 220)
    back = cv2.cvtColor(np.frombuffer(_nv12(picture), np.uint8).reshape(72, 64), cv2.COLOR_YUV2BGR_NV12)
    assert np.abs(back.astype(int) - picture).max() < 8


def test_the_card_fits_every_size():
    for size in ((640, 480), (1280, 720), (160, 120)):
        assert card(*size).shape == (size[1], size[0], 3) and card(*size).max() > 150


def test_linux_camera_names(tmp_path):
    from privcensored.camera import _on_linux

    for number, index, name in ((0, 0, "HD Webcam"), (1, 1, "HD Webcam"), (10, 0, "Other"), (2, 0, "Second")):
        folder = tmp_path / f"video{number}"
        folder.mkdir()
        (folder / "index").write_text(f"{index}\n")
        (folder / "name").write_text(f"{name}\n")
    assert [(c.number, c.name) for c in _on_linux(tmp_path)] == [(0, "HD Webcam"), (2, "Second"), (10, "Other")]


# --- the page -------------------------------------------------------------------

from test_privcensored import window  # noqa: E402, F401 (fixture)


@pytest.fixture
def page(window, monkeypatch, tmp_path):  # noqa: F811
    from privcensored.camera import CameraInfo

    page = window.live_page
    monkeypatch.setattr(type(page), "look_for_cameras", lambda self: None)
    monkeypatch.setattr(Live, "_detector", staticmethod(lambda kind, least: PretendSearch(0.01)))
    page._camera_of = lambda info, quality: PretendCamera(lambda t: (100, 100))
    page.settings.setValue("live_folder", str(tmp_path / "films"))
    window.resize(1440, 900)
    window.show()
    window._open_place("live")
    page._show_cameras([CameraInfo(0, "Pretend")])
    yield page
    page.end()


def wait(page, until, seconds=8):
    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        if until():
            return
        time.sleep(0.01)
    raise AssertionError("this did not happen in time")


def turn_on(page):
    page.power.click()
    wait(page, lambda: page.live.state.camera == "on" and not page.live.state.hidden and page.feed.image)


def test_the_camera_is_off_until_it_is_turned_on(window, page):  # noqa: F811
    assert not page.on and page.feed.image is None and not page.record.button.isEnabled()
    assert "off" in page.feed.message
    turn_on(page)
    assert "on" in window.places.buttons["live"].text() and "1 covered" in page._words()[0]
    page.power.click()
    wait(page, lambda: not page.on)
    assert page.feed.image is None and window.places.buttons["live"].text() == "Live camera"


def test_the_camera_stays_on_while_files_are_open(window, page):  # noqa: F811
    turn_on(page)
    window._open_place("files")
    assert page.on and window.places.buttons["live"].property("live") and window.export_button.isVisible()
    window._open_place("live")
    assert page.on and not window.export_button.isVisible()


def test_recording_from_the_page(page, tmp_path):
    turn_on(page)
    page.record.button.click()
    wait(page, lambda: page.recorder.seconds > 0.5)
    page.record.button.click()
    wait(page, lambda: page.recorder is None)
    assert page.last_recording.parent == tmp_path / "films" and "Saved" in page.record.hint.text()
    with av.open(str(page.last_recording)) as file:
        pictures = [f.to_ndarray(format="bgr24") for f in file.decode(video=0)]
    assert len(pictures) > 10 and all(red(p) == 0 for p in pictures)


def test_turning_the_camera_off_saves_the_recording(page):
    turn_on(page)
    page.record.button.click()
    wait(page, lambda: page.recorder.seconds > 0.3)
    page.power.click()
    wait(page, lambda: not page.on)
    assert page.last_recording and page.last_recording.exists() and page.record.button.text().strip() == "Record"


def test_closing_the_program_saves_the_recording(window, page, tmp_path):  # noqa: F811
    turn_on(page)
    page.record.button.click()
    wait(page, lambda: page.recorder.seconds > 0.3)
    window.hide()  # no question
    window.close()
    assert not page.on
    (film,) = (tmp_path / "films").iterdir()
    with av.open(str(film)) as file:
        assert sum(1 for _ in file.decode(video=0)) > 5


def test_hide_everything_by_key_also_before_the_camera_is_on(window, page):  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.keyClick(window, Qt.Key.Key_H)
    assert page.hide_button.isChecked()
    page.power.click()
    wait(page, lambda: page.live.state.camera == "on")
    time.sleep(0.8)
    wait(page, lambda: page.live.state.hidden == "user")
    assert is_card(page.newest.picture)
    QTest.keyClick(window, Qt.Key.Key_H)
    wait(page, lambda: not page.live.state.hidden)


def test_the_window_for_obs_shows_the_covered_picture(page):
    page.obs.button.click()
    assert page.window_for_obs.isVisible() and page.window_for_obs.windowTitle() == "PrivCensored Live"
    turn_on(page)
    wait(page, lambda: page.window_for_obs.feed.image.width() == 320)
    page.window_for_obs.close()
    assert not page.obs.button.isChecked()


def test_the_look_is_remembered_and_strong_at_first(page):
    import json

    assert page.layers[0].effect == "cover" and page.layers[0].opacity == 100
    page.layers[0].effect = "emoji"
    page._look_changed()
    assert json.loads(page.settings.value("live_look"))[0]["effect"] == "emoji"
    page.settings.setValue("live_look", "broken")
    assert page._saved_look()[0].effect == "cover"


def test_a_missing_virtual_camera_says_what_to_do(page, monkeypatch):
    from privcensored.outputs import NoVirtualCamera
    from privcensored.ui import live_page

    def none(size):
        raise NoVirtualCamera("Needs OBS Studio")

    monkeypatch.setattr(live_page, "virtual_camera", none)
    turn_on(page)
    page.virtual.button.click()
    assert not page.virtual.button.isChecked() and "Needs OBS" in page.virtual.hint.text()


def test_no_camera(page):
    page._show_cameras([])
    assert not page.power.isEnabled() and "Connect a camera" in page.info.text()


def test_the_guide_opens_every_page(window):  # noqa: F811
    from privcensored.ui.live_guide import PAGES, LiveGuide

    for name in PAGES:
        assert LiveGuide(name).tabs.tabText(LiveGuide(name).tabs.currentIndex()) == name
