"""Found by driving the darkroom window from outside, with a mouse and keys."""
from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from privcensored.detector import Face, Nudge
from privcensored.effects import Layer
from privcensored.tracking import Analysis, join
from privcensored.ui.model import MediaFile
from privcensored.ui.recovery_worker import without_pictures
from test_privcensored import cards, face, open_photo, window  # noqa: F401 (fixtures)
from test_window import person, two_faces, video  # noqa: F401 (fixtures)

LEFT, NONE = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier


def spot(video, time, row=2):
    return QPoint(round(video.lanes._x(time)), 22 + round((row + 0.5) * video.lanes.lane_height))


def found_again(video, *kinds):
    """What a new search finds: the same people, without what was drawn."""
    old = video.file.outdated
    for kind in kinds:
        a = old[kind]
        people = [replace(p, whole=()) for p in a.people if (p.kind == "face") == (kind == "face") and not p.drawn]
        video._keep_analysis(video.file.path, kind, Analysis(a.times, people, size=a.size))


def test_the_window_changes_while_a_part_is_dragged(video):
    """A search that ends meanwhile, or Esc, makes the lanes anew."""
    view = video.lanes.viewport()
    QTest.mousePress(view, LEFT, NONE, spot(video, 0.4))
    QTest.mouseMove(view, spot(video, 1.0))
    video._faces_changed()
    video._clear_marks()
    assert video.lanes.part  # still shown
    QTest.mouseRelease(view, LEFT, NONE, spot(video, 1.0))
    who, start, end = video.part
    assert who == 2 and (start, end) == (pytest.approx(0.4, abs=0.02), pytest.approx(1.0, abs=0.02))


def test_another_file_while_a_part_is_dragged(video):
    view = video.lanes.viewport()
    QTest.mousePress(view, LEFT, NONE, spot(video, 0.4))
    QTest.mouseMove(view, spot(video, 1.0))
    video._remove_file()
    QTest.mouseRelease(view, LEFT, NONE, spot(video, 1.0))
    assert video.part is None and not video.lanes.held


def test_settings_still_count_after_undoing_a_cover(window, tmp_path, face):
    """The panel went on with a layer that was not in the file any more, and added it as a second one."""
    file = two_faces(window, tmp_path, face)
    window._toggle_person(1)
    window._undo()
    window.panel.face_look.controls["width"].setValue(150)
    assert [layer.width for layer in file.layers] == [150]


def test_a_removed_box_is_not_moved_on(window, tmp_path, face):
    two_faces(window, tmp_path, face)
    window._add_box(200, 100, 60, 60)
    window._remove_drawn([3])
    window._nudge(3, "face", Nudge(dx=0.5))  # the mouse is still held
    assert cards(window) == {1: "covered", 2: "covered"}


def with_choices(video):
    """Face 3 is visible, and Face 4 is drawn and moved by hand."""
    analysis = video.file.analysis
    analysis.cover(3, False)
    analysis.add_drawn(person(Face.from_box(200, 100, 40, 40), 4, range(10, 20), drawn=True).faces, None)
    analysis.set_nudge(4, "face", 0.5, Nudge(dx=1.0))
    video._faces_changed()


def by_hand(video):
    analysis = video.file.analysis
    drawn = [p for p in analysis.people if p.drawn]
    assert len(drawn) == 1 and drawn[0].number in analysis.adjust
    return sorted(card.state for card in video.file.cards() if card.name.startswith("Face"))


def test_how_much_to_find_changed_twice_keeps_all_choices(video):
    """The second change came when only the 18+ search was done again."""
    with_choices(video)
    before = by_hand(video)
    video._forget_results(video.file)
    found_again(video, "body")
    video._forget_results(video.file)
    found_again(video, "face", "body")
    assert by_hand(video) == before and "visible" in before


def test_choices_wait_for_a_kind_that_is_turned_on_again(video):
    with_choices(video)
    before = by_hand(video)
    video._forget_results(video.file)
    video.panel._turn("face", False)
    found_again(video, "body")
    video.panel._turn("face", True)
    found_again(video, "face")
    assert by_hand(video) == before


def test_a_crash_during_a_new_search_keeps_all_choices(video, monkeypatch):
    import pickle

    from privcensored import recovery

    with_choices(video)
    before, store = by_hand(video), {}
    video._forget_results(video.file)

    class Saver:
        def ask(self, states):
            files, row, results = states[0]
            store.update({name: pickle.dumps(without_pictures(a)) for name, a in results.items()})
            store["session"] = pickle.dumps((files, row))

        def end(self):
            pass

    class Vault:
        def read(self, name):
            return pickle.loads(store[name]) if name in store else None

    video.saver = Saver()
    video._save_session()
    video._remove_file()
    monkeypatch.setattr(recovery, "vault", Vault)
    assert video.bring_back() and video.file.missing == ("face", "body")
    found_again(video, "face", "body")
    assert by_hand(video) == before
    video.saver = None


def test_an_own_look_does_not_go_to_someone_else_in_a_changed_file(window, tmp_path, face, monkeypatch):
    from privcensored import recovery
    from privcensored.ui.recovery_worker import Saved

    file = two_faces(window, tmp_path, face, [Layer(effect="cover"), Layer(effect="cover", opacity=0, person=1)])
    saved = Saved(file.path, (1, 1), [layer.to_dict() for layer in file.layers], file.sensitivity, file.faces, file.done)
    window._remove_file()
    monkeypatch.setattr(recovery, "vault", lambda: type("Vault", (), {"read": lambda _, name: ([saved], 0)})())
    assert window.bring_back()
    assert [layer.person for layer in window.file.layers] == [None] and window.file.missing


def test_a_hand_made_cover_keeps_its_place_when_nobody_is_found_again(face):
    times = [i / 25 for i in range(50)]
    old = Analysis(times, [person(face, 1, range(10))])
    old.set_part(1, 1.0, 1.5, True)
    old.set_nudge(1, "face", 1.2, Nudge(dx=2.0))
    new = join(None, Analysis(times, []), "face", old)
    assert [f.adjust["face"].dx for f in new.faces_at(1.2)] == [2.0]


def test_an_export_right_after_changing_how_much_to_find(window, tmp_path, face, monkeypatch):
    file = two_faces(window, tmp_path, face)
    window.how_much.buttons.buttons[65].click()
    monkeypatch.setattr(window.export_window, "exec", lambda: 0)
    window._export_or_cancel()
    assert file.missing == ("face",) and "still being searched" in window.export_window.note.text()


def test_an_export_does_not_bring_back_an_old_search(video):
    """How much to find was changed while the export searched with the old number."""
    from types import SimpleNamespace

    file, found = video.file, video.file.analysis
    video.worker = SimpleNamespace(jobs=[SimpleNamespace(source=file.path, threshold=file.threshold)])
    video.how_much.buttons.buttons[65].click()
    video._detect_again()
    video._keep_searched(file.path, "face", found)
    still = file.analysis
    video.how_much.buttons.buttons[40].click()
    video._keep_searched(file.path, "face", found)
    video.worker = None
    assert still is None and file.analysis is not None


def test_space_does_not_press_a_button_that_was_left_with_the_mouse(window, tmp_path, face):
    from test_window import show

    two_faces(window, tmp_path, face)
    window.resize(1440, 900)
    show(window)
    window.found.uncover.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.mouseClick(window.transport.before, LEFT)
    QTest.keyClick(window.app.focusWidget() or window, Qt.Key.Key_Space)
    assert cards(window) == {1: "covered", 2: "covered"}
