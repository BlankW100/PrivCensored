"""The window: what it says must be what the export does, and no change may get lost."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit

from privcensored.detector import Face
from privcensored.effects import Layer, is_covered
from privcensored.tracking import Analysis, Person
from privcensored.ui.file_strip import PictureTask, StripPainter, coarse
from privcensored.ui.model import MediaFile, clock, read_clock
from privcensored.ui.photo_workers import PhotoLoader
from test_privcensored import cards, face, make_video, open_photo, window  # noqa: F401 (fixtures)

Key, Mod, LEFT = Qt.Key, Qt.KeyboardModifier, Qt.MouseButton.LeftButton


def person(face, number, frames, kind="face", drawn=False):
    return Person(number, {i: replace(face, kind=kind, manual=drawn, person=number) for i in frames}, drawn=drawn)


@pytest.fixture
def video(window, tmp_path, face, monkeypatch):
    """A searched video of 2 seconds: Face 1 comes twice, a body part, and Face 2."""
    make_video(tmp_path / "v.mp4", frames=50, audio=None)
    monkeypatch.setattr(type(window), "_search_next", lambda self: None)
    window.add_files([tmp_path / "v.mp4"])
    people = [person(face, 1, [*range(5, 15), *range(30, 40)]), person(face, 2, range(20, 50), "genitals"),
              person(face, 3, range(50))]
    window.file.layers[:] = [Layer(effect="cover"), Layer(region="body", effect="cover")]
    window.file.analysis = Analysis([i / 25 for i in range(50)], people, searched=frozenset({"face", "body"}))
    window.panel.show_look(window.file.layers)
    window.resize(1440, 900)
    show(window)
    window._faces_changed()
    return window


def show(window):
    window.show()
    window.activateWindow()
    window.app.processEvents()


def two_faces(window, tmp_path, face, layers=None):
    faces = [replace(face, manual=False, person=1), replace(Face.from_box(10, 10, 60, 70), manual=False, person=2)]
    return open_photo(window, tmp_path, "a.png", faces, layers or [Layer(effect="cover")])


# --- how much to find ---------------------------------------------------------


def test_how_much_to_find(window, tmp_path, face):
    first = open_photo(window, tmp_path, "a.png", [replace(face, manual=False, person=1)], [Layer(effect="cover")])
    other = open_photo(window, tmp_path, "b.png", [], [Layer(effect="cover")])
    amount = window.how_much
    assert amount.buttons.value == 40 and amount.text.text().startswith("Normal:")
    window.files.setCurrentRow(0)
    amount.buttons.buttons[65].click()
    assert first.sensitivity == 65 and window.sensitivity.value() == 65 and window.detect_timer.isActive()
    assert "may cover wrong things" in amount.text.text()
    window.files.setCurrentRow(1)  # before the new search started
    assert first.missing == ("face",) and not first.faces
    assert other.sensitivity == 40 and amount.buttons.value == 40 and not other.missing
    window.sensitivity.setValue(52)
    assert not any(one.isChecked() for one in amount.buttons.buttons.values())
    assert "Own number: 52" in amount.text.text() and "%" not in window.sensitivity.field.text()


def test_a_new_search_keeps_what_was_changed_by_hand(window, tmp_path, face):
    file = two_faces(window, tmp_path, face)
    window._toggle_person(2)
    window.how_much.buttons.buttons[25].click()
    window._detect_again()
    assert [f.person for f in file.faces] == [2] and not file.faces[0].enabled and file.missing == ("face",)


# --- numbers ------------------------------------------------------------------


def test_typed_numbers(window, tmp_path, face):
    file = two_faces(window, tmp_path, face)
    show(window)
    window.panel.open("face")
    field = window.panel.face_look.controls["width"].field

    def enter(text):
        field.setFocus()
        field.selectAll()
        QTest.keyClicks(field, text)
        QTest.keyClick(field, Key.Key_Return)
        return file.layers[0].width

    assert field.text() == "100%"
    assert [enter(text) for text in ("120", "130 %", "99,6", "9999", "1")] == [120, 130, 100, 250, 50]
    assert enter("abc") == 50 and field.text() == "50%"
    assert enter("-") == 50 and enter("1e2") == 50 and enter("") == 50
    QTest.keyClick(field, Key.Key_Up)
    QTest.keyClick(field, Key.Key_Up, Mod.ShiftModifier)
    assert file.layers[0].width == 61
    field.selectAll()
    QTest.keyClicks(field, "77")
    assert file.layers[0].width == 61  # not yet
    QTest.mouseClick(window.transport.before, LEFT)  # clicking a button leaves the field
    assert file.layers[0].width == 77
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "200")
    QTest.keyClick(field, Key.Key_Escape)
    assert file.layers[0].width == 77 and field.text() == "77%"


def test_the_wheel_changes_nothing(window, tmp_path, face):
    two_faces(window, tmp_path, face)
    show(window)
    control = window.panel.face_look.controls["width"]
    for widget in (control.slider, control.field, window.panel.face_look.controls["region"]):
        spot = QPointF(5, 5)
        event = QWheelEvent(spot, widget.mapToGlobal(spot), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
                            Mod.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        window.app.sendEvent(widget, event)
    assert control.value() == 100 and window.file.layers[0].region == "face"


# --- undo and redo ------------------------------------------------------------


def test_undo_and_redo_for_settings_and_covers(window, tmp_path, face):
    file = two_faces(window, tmp_path, face)
    show(window)
    look = window.panel.face_look
    slider = look.controls["width"].slider
    slider.setSliderDown(True)
    for value in range(101, 140):
        slider.setValue(value)
    slider.setSliderDown(False)
    assert len(file.undo) == 1  # one drag is one step
    window._toggle_person(1)
    look.controls["height"].setValue(150)
    look.switch.click()
    assert not file.layers and len(file.undo) == 4
    window._undo()
    assert look.switch.isChecked() and file.layers[0].height == 150
    window._undo()
    window._undo()
    assert file.layers[0].height == 100 and file.layers[0].width == 139 and file.faces[0].enabled
    window._undo()
    assert file.layers[0].width == 100 and not window.transport.undo.isEnabled()
    for _ in range(4):
        window._redo()
    assert not file.layers and not file.faces[0].enabled and not window.transport.redo.isEnabled()
    window._undo()
    assert look.layer is file.layers[0]  # the panel changes the look that is shown
    look.controls["width"].setValue(90)
    assert file.layers[0].width == 90 and not file.redo


def test_results_that_come_later_are_kept_by_undo(window, tmp_path, face):
    from privcensored.ui.photo_workers import Task

    file = two_faces(window, tmp_path, face)
    window.panel.body_look.switch.click()
    file.done = frozenset({"face"})
    window._toggle_person(1)
    window._undo()
    found = [replace(Face.from_box(200, 100, 50, 50), kind="genitals", manual=False)]
    window._on_photo_searched(Task(file.path, "body", file.threshold, False, file.round), found, [None], "")
    window._redo()
    assert len(file.faces) == 3 and not file.faces[0].enabled
    window._undo()
    assert len(file.faces) == 3 and file.faces[0].enabled


# --- the list on the left -----------------------------------------------------


def test_choosing_several_and_shortcuts(window, tmp_path, face):
    file = two_faces(window, tmp_path, face)
    show(window)
    rows = window.found.list
    spot = lambda row: rows.visualItemRect(rows.item(row)).topLeft() + QPoint(70, 12)
    QTest.mouseClick(rows.viewport(), LEFT, Mod.NoModifier, spot(0))
    assert window.chosen == [1] and window.preview.selected == 1
    QTest.mouseClick(rows.viewport(), LEFT, Mod.ControlModifier, spot(1))
    assert window.chosen == [1, 2] and window.found.uncover.text() == "Uncover 2"
    QTest.keyClick(rows, Key.Key_V)
    assert cards(window) == {1: "visible", 2: "visible"}
    QTest.keyClick(rows, Key.Key_Escape)
    assert window.chosen == [] and not window.found.chosen_people
    QTest.keyClick(rows, Key.Key_A, Mod.ControlModifier)
    QTest.keyClick(window, Key.Key_C)
    assert cards(window) == {1: "covered", 2: "covered"}
    window._choose([])
    QTest.keyClick(window, Key.Key_Down)
    QTest.keyClick(window, Key.Key_Down)
    assert window.chosen == [2] and window.found.chosen_people == [2]
    QTest.keyClick(window, Key.Key_Z, Mod.ControlModifier)
    assert not file.faces[0].enabled


def test_no_shortcut_while_typing(window, tmp_path, face):
    file = two_faces(window, tmp_path, face)
    show(window)
    window._choose([1])
    text = next(f for f in window.panel.face_look.findChildren(QLineEdit) if f.accessibleName() == "Text")
    text.setFocus()
    QTest.keyClicks(text, "vdb 0f")
    QTest.keyClick(text, Key.Key_Down)
    assert file.layers[0].text == "vdb 0f" and cards(window)[1] == "covered" and window.chosen == [1]
    assert not window.draw_button.isChecked() and not window.transport.before.isChecked() and not window.full


def test_a_drawn_box_can_be_left_visible_or_removed(window, tmp_path, face):
    file = two_faces(window, tmp_path, face)
    window._add_box(200, 100, 60, 60)
    assert window.chosen == [3] and cards(window)[3] == "covered"
    window._toggle_person(3)
    assert cards(window)[3] == "visible" and not is_covered(file.faces[2], file.layers)
    window._remove_drawn([1])  # was found, not drawn
    assert len(file.faces) == 2 + 1
    QTest.keyClick(window, Key.Key_Delete)
    assert len(file.faces) == 2 and window.chosen == []
    window._undo()
    assert len(file.faces) == 3 and len(window.media) == 1


def test_a_choice_does_not_move_to_the_next_file(window, tmp_path, face):
    two_faces(window, tmp_path, face)
    window._choose([1, 2])
    open_photo(window, tmp_path, "b.png", [replace(face, manual=False, person=1)], [Layer(effect="cover")])
    assert window.chosen == [] and window.found.chosen_people == [] and window.preview.selected == -1


# --- files along the bottom ---------------------------------------------------


def test_small_pictures_never_show_what_is_not_searched(tmp_path, face):
    pixels = np.random.default_rng(3).integers(0, 255, (240, 320, 3), np.uint8)
    Image.fromarray(pixels).save(tmp_path / "a.png")
    painter, made = StripPainter(PhotoLoader(1600)), []
    painter.made.connect(lambda *what: made.append(what))
    look = (Layer(effect="cover"),)
    for faces, known in (((), False), ((face,), True), ((replace(face, enabled=False),), True)):
        painter.work(PictureTask(tmp_path / "a.png", look, faces, known, 1))
    blurred, covered, bare = (picture for _, _, picture, _ in made)
    assert np.abs(np.diff(blurred.astype(int), axis=1)).max() < 40  # no detail left
    assert covered[110, 150].max() == 0 and np.array_equal(bare[..., ::-1], pixels)
    broken = (Layer(effect="image", image_path=str(tmp_path / "gone.png")),)
    painter.work(PictureTask(tmp_path / "a.png", broken, (face,), True, 2))
    assert np.array_equal(made[-1][2], coarse(pixels[..., ::-1]))


def test_the_row_of_files_tells_what_stays_visible(window, tmp_path, face):
    two_faces(window, tmp_path, face)
    assert window.files.info(0).state == "ready"
    window._toggle_person(2)
    assert window.files.info(0).state == "bare" and "1 visible" in window.files.info(0).words
    window._undo()
    window.panel.face_look.switch.click()
    assert window.files.info(0).state == "bare"
    window._undo()
    number = window.file.pictures
    window._on_strip_picture(window.file.path, number - 1, np.zeros((9, 9, 3), np.uint8), None)
    assert window.files.info(0).picture is None  # it was made before the last change
    window._on_strip_picture(window.file.path, number, np.zeros((9, 9, 3), np.uint8), None)
    assert window.files.info(0).picture is not None


def test_delete_removes_a_file_only_in_the_row_of_files(window, tmp_path, face):
    two_faces(window, tmp_path, face)
    open_photo(window, tmp_path, "b.png", [], [Layer(effect="cover")])
    show(window)
    QTest.keyClick(window, Key.Key_Delete)
    assert len(window.media) == 2
    QTest.keyClick(window.files, Key.Key_Delete)
    assert [file.path.name for file in window.media] == ["a.png"] and window.file is window.media[0]
    assert (tmp_path / "b.png").exists()


# --- videos -------------------------------------------------------------------


@pytest.mark.parametrize("text,seconds", [
    ("0:14.2", 14.2), ("14,5", 14.5), ("1:02:03", 3723), ("7", 7), ("", None), ("abc", None), ("-3", None),
    ("nan", None), ("1:2:3:4", None), ("1:-2", None), ("inf", None),
])
def test_typed_times(text, seconds):
    assert read_clock(text) == seconds


def test_times_in_words():
    assert [clock(59.96), clock(3725), clock(14.2, True), clock(0.3, True)] == ["0:59", "1:02:05", "0:14.2", "0:00.3"]


def test_lanes_show_when_and_what(video):
    by_name = {lane.card.name: lane for lane in video.lanes.lanes}
    parts = by_name["Face 1"].parts
    assert [(round(p.start, 2), round(p.end, 2), p.state) for p in parts] == [
        (0.2, 0.6, "covered"), (1.2, 1.6, "covered")]
    assert by_name["Face 2"].parts[0].end == pytest.approx(2.0)
    video.file.layers[1].region = "breasts"  # leaves the other kind out
    video._look_changed()
    by_name = {lane.card.name: lane for lane in video.lanes.lanes}
    assert by_name["Genitals"].parts[0].state == "visible" and by_name["Face 1"].parts[0].state == "covered"
    for lane in video.lanes.lanes:  # the same as the export
        for part in lane.parts:
            faces = {f.person: f for f in video.file.analysis.faces_at((part.start + part.end) / 2)}
            assert is_covered(faces[lane.card.person], video.file.layers) == (part.state == "covered")


def test_clicks_in_the_lanes(video):
    lanes = video.lanes
    y = 22 + lanes.lane_height // 2
    QTest.mousePress(lanes.viewport(), LEFT, Mod.NoModifier, QPoint(round(lanes._x(1.3)), y))
    assert video.chosen == [1] and video.found.chosen_people == [1] and video.preview.selected == 1
    assert video.target == pytest.approx(1.3, abs=0.01) and lanes.held
    QTest.mouseRelease(lanes.viewport(), LEFT, Mod.NoModifier, QPoint(round(lanes._x(1.3)), y))
    video._arrive()
    assert video.time == pytest.approx(1.32, abs=0.03) and not lanes.held
    QTest.mouseClick(lanes.viewport(), LEFT, Mod.NoModifier, QPoint(lanes.left - 30, y))
    assert cards(video)[1] == "visible" and lanes.lanes[0].parts[0].state == "visible"
    lanes.duration = 60.0
    time = lanes._time_at(600)
    lanes.set_zoom(5, 600)
    assert lanes._time_at(600) == pytest.approx(time, abs=0.05)
    lanes.set_zoom(0.1)
    assert lanes.zoom == 1 and not lanes.horizontalScrollBar().maximum()


def test_one_frame_and_typed_time(video):
    seen = [video.time]
    for _ in range(3):
        QTest.keyClick(video, Key.Key_Period)
        seen.append(video.time)
    for _ in range(4):
        QTest.keyClick(video, Key.Key_Comma)
        seen.append(video.time)
    assert np.allclose(seen, [0, 0.04, 0.08, 0.12, 0.08, 0.04, 0, 0], atol=0.002)
    field = video.transport.clock
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "0:01.2")
    QTest.keyClick(field, Key.Key_Return)
    video._arrive()
    assert video.time == pytest.approx(1.2, abs=0.002) and field.text() == "0:01.2"
    assert not field.hasFocus()  # Space plays from here
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, "soon")
    QTest.keyClick(field, Key.Key_Return)
    assert field.text() == "0:01.2" and video.target is None
    video._skip(-5)
    assert video.target == 0
    QTest.keyClick(video, Key.Key_End)
    video._arrive()
    assert video.time == pytest.approx(1.96, abs=0.002)


def test_a_person_chosen_in_the_list_is_shown(video):
    video._show_video_frame(0.8)
    video._picked([1], 1)
    assert video.file.analysis.index_at(video.time) in video.file.person(1).faces
    video._go_to_start(3)
    assert video.time == 0 and video.chosen == [3]


def test_undo_in_a_video_covers_choices_and_settings(video):
    video._cover_everyone(False, [1, 3])
    video.panel.face_look.controls["opacity"].setValue(0)
    assert set(cards(video).values()) == {"visible", "covered"}
    video._undo()
    assert video.file.layers[0].opacity == 100 and cards(video) == {1: "visible", 3: "visible", 2: "covered"}
    video._undo()
    assert set(cards(video).values()) == {"covered"}
    video._redo()
    assert cards(video)[1] == "visible" and video.file.analysis.visible == {1, 3}


# --- what is remembered -------------------------------------------------------


def test_the_window_remembers_its_shape_and_no_names(video, tmp_path):
    from PySide6.QtCore import QSettings

    from privcensored.ui.main_window import MainWindow

    video.who._stretch(60)
    tall = video.who.tall
    video.who.fold(False)
    video.panel.open("search")
    video.panel.face_look._show_more()
    video.resize(800, 700)  # the test screen has 800 x 800
    video.close()
    settings = QSettings()
    settings.sync()
    assert not any("v.mp4" in str(settings.value(key)) for key in settings.allKeys())
    again = MainWindow()
    try:
        assert (again.width(), again.height()) == (800, 700)
        assert again.who.tall == tall and not again.who.is_open and again.panel.face_look.more
        assert [key for key, one in again.panel.sections.items() if one.header.isChecked()] == ["search"]
    finally:
        again.close()


def test_recovery_opens_the_same_file(window, tmp_path, face, monkeypatch):
    from privcensored import recovery
    from privcensored.ui.recovery_worker import Saved, stamp_of

    first = two_faces(window, tmp_path, face)
    second = open_photo(window, tmp_path, "b.png", [replace(face, manual=False, person=1)], [Layer(effect="cover")])
    second.faces = [replace(second.faces[0], enabled=False)]
    saved = [Saved(f.path, stamp_of(f.path), [l.to_dict() for l in f.layers], f.sensitivity, f.faces, f.done)
             for f in (first, second, replace(first, path=tmp_path / "gone.png"))]
    while window.media:
        window._remove_file()

    class Vault:
        def read(self, name):
            return {"session": (saved, 1)}.get(name)

    monkeypatch.setattr(recovery, "vault", Vault)
    assert window.bring_back()
    assert [f.path.name for f in window.media] == ["a.png", "b.png"] and window.file is window.media[1]
    assert window.files.currentRow() == 1 and window.files.info(1).state == "bare"
    window.thumbs.wait(10)


def test_the_longest_words_fit_the_smallest_window(video):
    """Nothing in the bar under the picture is cut off, whatever is shown."""
    for width in (1080, 1180, 1366, 1440, 1920):
        video.resize(width, 700)
        video.app.processEvents()
        bar = video.transport
        for moved in (True, False):
            bar.show_reset(moved)
            assert bar.layout().minimumSize().width() <= bar.width(), (width, moved)


def test_a_file_knows_its_people(face):
    file = MediaFile(Path("a.png"), [Layer(region="eyes")])
    file.faces = [replace(face, person=1, kind="breasts"), replace(face, person=2, manual=False),
                  replace(face, person=3)]
    assert [(card.name, card.drawn) for card in file.cards()] == [("Face 1", False), ("Face 2", True)]
