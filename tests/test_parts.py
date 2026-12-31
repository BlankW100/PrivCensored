"""Parts of a video, moments to check, joining and looks for one person."""
import pickle
import random
from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest

from privcensored.detector import Face, Nudge
from privcensored.effects import (
    MEDIUM, STRONG, WEAK, Layer, apply_layers, drop_looks, general_layers, is_covered, join_looks, layer_areas,
    layer_covers, person_layer, privacy_level, renumber_looks,
)
from privcensored.media import VideoReader, export_photo, export_video, load_image
from privcensored.recovery import Session, Vault
from privcensored.tracking import Analysis, Part, Person, Tracker, join
from privcensored.ui.recovery_worker import choices_of, without_pictures

SIZE = (640, 360)
LOOK = [Layer(effect="cover")]


def box(x, y=100, score=0.9, kind="face", size=50):
    return replace(Face.from_box(x, y, size, size * 1.2), score=score, manual=False, kind=kind)


def person(number, start, stop, x=100, speed=0, **more):
    return Person(number, {i: box(x + speed * i, **more) for i in range(start, stop)})


def video(*people, frames=250, cuts=()):
    return Analysis([i / 25 for i in range(frames)], list(people), list(cuts), size=SIZE)


def shown(analysis, time):
    return {f.person: f.enabled for f in analysis.faces_at(time)}


def covers(analysis, time):
    return [f for f in analysis.faces_at(time) if f.enabled]


class Script:
    """A detector that reports what `script(frame_number)` returns."""

    threshold, sure = 0.6, 0.75

    def __init__(self, script):
        self.script, self.calls = script, 0

    def detect_video(self, _frame, _least=None):
        self.calls += 1
        return self.script(self.calls - 1)

    def look_near(self, *_):
        return None

    def confirm(self, *_):
        return True


def searched(script, frames=250, picture=lambda i: 0):
    tracker = Tracker(Script(script))
    for i in range(frames):
        tracker.add_frame(i / 25, np.full((360, 640, 3), picture(i), np.uint8))
    return tracker.finish()


# --- parts ---


def test_only_a_part_is_left_visible():
    analysis = video(person(1, 0, 250), person(2, 0, 250, 400))
    analysis.set_part(1, 2.0, 4.0, False)
    assert [shown(analysis, t)[1] for t in (1.96, 2.0, 3.96, 4.0)] == [True, False, False, True]
    assert shown(analysis, 3)[2] is True
    assert analysis.lane(1, LOOK) == [Part(0, 2, "covered"), Part(2, 4, "visible"), Part(4, 10, "covered")]
    analysis.set_part(1, 1.0, 5.0, True)
    assert analysis.lane(1, LOOK) == [Part(0, 10, "covered")]


def test_a_frame_that_is_partly_inside_is_covered():
    analysis = video(person(1, 0, 250))
    analysis.set_part(1, 2.01, 4.01, False)
    assert shown(analysis, 2.0)[1] and not shown(analysis, 2.04)[1] and shown(analysis, 4.0)[1]
    analysis.set_part(1, 3.01, 3.02, True)
    assert shown(analysis, 3.0)[1] and not shown(analysis, 3.04)[1]
    before = analysis.parts
    analysis.set_part(1, 2.5, 2.51, False)  # not even one frame
    analysis.set_part(99, 0, 5, False)
    assert analysis.parts == before


def test_parts_never_overlap_and_the_last_choice_wins():
    rng = random.Random(4)
    analysis = video(person(1, 0, 250))
    expected = [True] * 250
    for _ in range(300):
        a, b = sorted(rng.sample(range(251), 2))
        covered = rng.random() < 0.5
        analysis.set_part(1, a / 25, b / 25, covered)
        expected[a:b] = [covered] * (b - a)
        marks = analysis.parts[1]
        assert all(y[0] - x[1] > -1e-9 for x, y in zip(marks, marks[1:]))
        assert all(end - start > 0.039 for start, end, _ in marks)
        assert not any(x[2] == y[2] and y[0] - x[1] < 1e-6 for x, y in zip(marks, marks[1:]))
    assert [shown(analysis, i / 25)[1] for i in range(250)] == expected
    lane = analysis.lane(1, LOOK)
    assert lane[0].start == 0 and lane[-1].end == pytest.approx(10)
    assert all(x.end == y.start and x.state != y.state for x, y in zip(lane, lane[1:]))


def test_a_cover_without_a_face_glides_or_holds():
    one = Person(1, {**person(1, 50, 100, 100).faces, **person(1, 150, 200, 300).faces})
    analysis = video(one)
    assert not analysis.faces_at(5)
    analysis.set_part(1, 0, 10, True)
    middle = (99 + 150) / 2 / 25
    assert covers(analysis, middle)[0].centre[0] == pytest.approx(225, abs=5)
    assert covers(analysis, 0)[0].centre[0] == pytest.approx(125)
    assert covers(analysis, 9.9)[0].centre[0] == pytest.approx(325)
    assert all(len(covers(analysis, i / 25)) == 1 for i in range(250))
    analysis.set_nudge(1, "face", 5, Nudge(dx=1))
    face = covers(analysis, middle)[0]
    assert layer_areas([face], LOOK[0])[0][1][0].cx == pytest.approx(face.centre[0] + 50, abs=1)


def test_a_cover_does_not_glide_towards_another_scene():
    analysis = video(person(1, 0, 50, 100), person(2, 150, 250, 500), cuts=[100])
    assert analysis.join_people(1, 2)
    analysis.set_part(1, 0, 10, True)
    assert covers(analysis, 3.9)[0].centre[0] == pytest.approx(125)
    assert covers(analysis, 4.1)[0].centre[0] == pytest.approx(525)


def test_the_switch_for_the_whole_person_clears_parts_but_never_uncovers():
    analysis = video(person(1, 50, 200))
    analysis.set_part(1, 3, 4, False)
    analysis.set_part(1, 0, 1, True)
    analysis.cover(1, True)
    assert shown(analysis, 3.5)[1] and shown(analysis, 0.5)[1]
    assert analysis.parts == {1: ((0.0, 1.0, True),)}
    analysis.cover(1, False)
    assert not analysis.parts and not any(covers(analysis, i / 25) for i in range(250))


@pytest.mark.parametrize("side,time,expected", (
    ("end", 6, (2, 6)), ("end", 3, (2, 3)), ("end", 1, (2, 2.04)), ("end", 99, (2, 10)),
    ("start", 1, (1, 4)), ("start", 3, (3, 4)), ("start", 9, (3.96, 4)), ("start", -5, (0, 4)),
))
def test_dragging_an_end(side, time, expected):
    analysis = video(person(1, 50, 100, 10, 2))
    now = analysis.move_end(1, 2, side, time)
    assert now == pytest.approx(expected[side == "end"])
    lane = [part for part in analysis.lane(1, LOOK) if part.state == "covered"]
    assert [part[:2] for part in lane] == [pytest.approx(expected)]
    inside = [bool(covers(analysis, i / 25)) for i in range(250)]
    assert inside == [expected[0] - 0.001 <= i / 25 < expected[1] - 0.001 for i in range(250)]


def test_a_part_covered_by_hand_counts_for_kinds_the_look_leaves_out():
    look = [Layer(region="body", effect="cover")]
    analysis = video(person(1, 0, 250, kind="male_chest"))
    assert [part.state for part in analysis.lane(1, look)] == ["visible"]
    analysis.set_part(1, 2, 4, True)
    assert [part.state for part in analysis.lane(1, look)] == ["visible", "covered", "visible"]
    for i in range(250):
        assert is_covered(analysis.faces_at(i / 25)[0], look) == (50 <= i < 100)


def test_the_lane_tells_what_the_export_does():
    rng = random.Random(8)
    analysis = video(person(1, 20, 90, 50), person(2, 130, 220, 80, kind="face"), person(3, 0, 250, 400))
    analysis.join_people(1, 2)
    for _ in range(40):
        analysis.set_part(rng.choice((1, 3)), rng.uniform(0, 10), rng.uniform(0, 10), rng.random() < 0.6)
    for number in (1, 3):
        lane = analysis.lane(number, LOOK)
        for i in range(250):
            state = next((p.state for p in lane if p.start - 1e-6 <= i / 25 < p.end - 1e-6), None)
            face = next((f for f in analysis.faces_at(i / 25) if f.person == number), None)
            if state != "check":
                assert state == (None if face is None else "covered" if is_covered(face, LOOK) else "visible")


def test_preview_and_export_agree_on_a_part_covered_by_hand(tmp_path):
    from test_privcensored import make_video

    path, target = tmp_path / "in.mp4", tmp_path / "out.mp4"
    make_video(path, frames=50, audio=None)
    analysis = Analysis([i / 25 for i in range(50)], [Person(1, {i: box(120, 80) for i in range(10)})], size=(320, 240))
    analysis.set_part(1, 1.0, 1.4, True)
    export_video(path, target, LOOK, analysis.faces_at, 1080)
    before, after = VideoReader(path), VideoReader(target)
    try:
        for i, hidden in ((5, True), (15, False), (24, False), (25, True), (30, True), (34, True), (35, False), (45, False)):
            time = i / 25
            faces = analysis.faces_at(time)
            preview = apply_layers(before.frame_at(time), faces, LOOK, time)
            saved = after.frame_at(time)
            assert np.abs(preview.astype(int) - saved).mean() < 6, f"frame {i}"
            spot = np.s_[90:130, 130:160]
            assert (saved[spot].mean() < 12) == hidden == (preview[spot].max() == 0), f"frame {i}"
    finally:
        before.close()
        after.close()


# --- checks ---


def test_a_lost_face_is_a_moment_to_check():
    analysis = searched(lambda i: [box(200 + i * 0.4)] if i < 75 or i >= 150 else [])
    assert len(analysis.people) == 2
    check, = analysis.checks()
    assert check.person == 1 and check.other == 2 and not check.covered and not check.done
    assert 3 < check.start < 4 and check.end == pytest.approx(analysis.times[analysis.people[1].first])
    assert check.reason.endswith("It is not covered here.")
    assert not any(covers(analysis, t) for t in np.arange(check.start, check.end - 0.01, 0.04))
    assert analysis.lane(1, LOOK)[-1] == Part(check.start, check.end, "check")

    analysis.set_part(1, check.start, check.end, True)
    check, = analysis.checks()
    assert check.done and check.covered and check.reason.endswith("It is covered here.")
    assert all(covers(analysis, t) for t in np.arange(check.start, check.end - 0.01, 0.04))


def test_a_lost_face_that_never_comes_back():
    analysis = searched(lambda i: [box(200)] if i < 75 else [])
    check, = analysis.checks()
    assert check.end - check.start == pytest.approx(2) and check.other is None
    analysis.mark_checked(1, check.start)
    assert analysis.checks()[0].done and all(part.state != "check" for part in analysis.lane(1, LOOK))
    analysis.mark_checked(1, check.start, False)
    assert not analysis.checks()[0].done
    analysis.cover(1, False)
    assert not analysis.checks(), "left visible anyway"


@pytest.mark.parametrize("script,picture", (
    (lambda i: [box(300 + i * 5)] if 300 + i * 5 < 600 else [], lambda i: 0),  # walks out to the right
    (lambda i: [box(300 - i * 4)] if 300 - i * 4 > -20 else [], lambda i: 0),
    (lambda i: [box(200)] if i < 100 else [], lambda i: 20 if i < 100 else 200),  # a cut
    (lambda i: [box(200)], lambda i: 0),
    (lambda i: [box(100 + i * 2), box(500 - i * 1.5, 105)], lambda i: 0),  # two pass, both covered
    (lambda i: [box(200)] if i % 25 < 15 else [], lambda i: 0),  # short dropouts, which are filled
    (lambda i: [box(200)] if i < 4 else [], lambda i: 0),  # seen too shortly to believe
))
def test_ordinary_moments_need_no_check(script, picture):
    assert searched(script, picture=picture).checks() == []


def test_weak_and_wild_covers_are_checked_and_reasons_are_true():
    weak = video(Person(1, {i: box(200, score=0.4 if 50 <= i < 100 else 0.9) for i in range(250)}))
    check, = weak.checks()
    assert (check.start, check.end) == (2, 4) and "not sure" in check.reason and check.covered
    weak.set_part(1, 2, 3, False)
    assert "only part of the time" in weak.checks()[0].reason
    jump = video(Person(1, {i: box(200 if i < 100 else 450) for i in range(250)}))
    assert ["jump" in check.reason for check in jump.checks()] == [True]
    grows = video(Person(1, {i: box(200, 60, size=50 if i < 100 else 150) for i in range(250)}))
    assert ["bigger" in check.reason for check in grows.checks()] == [True]


def test_crossing_matters_only_if_one_stays_visible():
    analysis = video(person(1, 0, 250, 50, 2), person(2, 0, 250, 550, -2))
    assert not analysis.checks()
    analysis.cover(1, False)
    check, = analysis.checks()
    assert check.person == 1 and check.other == 2 and check.start < 5 < check.end and "not covered" in check.reason
    analysis.cover(2, False)
    assert not analysis.checks()


def test_a_drawn_cover_that_ends_is_checked():
    analysis = video()
    analysis.add_drawn({i: replace(box(200), manual=True) for i in range(75, 125)}, None)
    assert [(c.start, c.end) for c in analysis.checks()] == [(1, 3), (5, 7)]


# --- joining ---


def test_joining_keeps_every_choice():
    analysis = video(person(1, 0, 60, 100), person(2, 100, 160, 200), person(3, 0, 250, 450))
    analysis.cover(2, False)
    analysis.set_part(1, 0, 1, False)
    analysis.set_nudge(1, "face", 1, Nudge(dx=0.5))
    old = {i: analysis.faces_at(i / 25) for i in range(250)}
    before = analysis.state()
    assert analysis.join_people(2, 1) is True
    assert [p.number for p in analysis.people] == [1, 3]
    for i, faces in old.items():
        now = analysis.faces_at(i / 25)
        assert [(f.x, f.enabled, f.adjust.get("face", Nudge())) for f in faces if f.person != 3] == [
            (f.x, f.enabled, f.adjust.get("face", Nudge())) for f in now if f.person != 3], i
    after = analysis.state()
    analysis.restore(before)
    assert [p.number for p in analysis.people] == [1, 2, 3] and shown(analysis, 5) == {2: False, 3: True}
    analysis.restore(after)
    assert [p.number for p in analysis.people] == [1, 3] and shown(analysis, 5) == {1: False, 3: True}


def test_people_seen_together_are_never_joined():
    analysis = video(person(1, 0, 250), person(2, 100, 120, 400), person(3, 0, 250, kind="breasts"))
    state = analysis.state()
    for pair in ((1, 2), (1, 3), (1, 1), (1, 9)):
        assert analysis.join_people(*pair) is False
    assert analysis.state() == state


def test_two_guesses_that_disagree_are_both_covered():
    one, two = person(1, 0, 50, 100), person(2, 100, 150, 400)
    one.faces.update({i: box(100, score=0) for i in range(50, 80)})
    two.faces.update({i: box(400, score=0) for i in range(60, 100)})
    analysis = video(one, two)
    analysis.join_people(1, 2)
    face, = covers(analysis, 70 / 25)
    assert face.x <= 100 and face.x + face.w >= 450


def test_a_gap_after_joining_is_checked_and_glides():
    analysis = searched(lambda i: [box(200 + i * 0.4)] if i < 75 or i >= 150 else [])
    analysis.join_people(1, analysis.checks()[0].other)
    check, = analysis.checks()
    assert check.person == 1 and not check.covered
    analysis.set_part(1, check.start, check.end, True)
    assert covers(analysis, 4.5)[0].centre[0] == pytest.approx(box(200 + 112 * 0.4).centre[0], abs=8)
    assert [part.state for part in analysis.lane(1, LOOK)] == ["covered"]


def test_diamonds():
    analysis = video(person(1, 0, 250))
    analysis.set_nudge(1, "face", 2, Nudge(dx=1))
    analysis.set_nudge(1, "eyes", 2, Nudge(dx=1))
    analysis.set_nudge(1, "face", 6, Nudge(dx=3))
    assert analysis.keys(1) == [2, 6] and analysis.keys(5) == []
    assert analysis.faces_at(4)[0].adjust["face"].dx == pytest.approx(2)
    analysis.remove_key(1, 2)
    assert analysis.keys(1) == [6]
    analysis.remove_key(1, 6)
    assert analysis.keys(1) == [] and 1 not in analysis.adjust


# --- undo, a new search and recovery ---


def busy():
    analysis = video(person(1, 0, 60, 100), person(2, 100, 160, 200), person(3, 0, 250, 450))
    analysis.searched = frozenset({"face"})
    for one in analysis.people:
        one.thumb = np.full((8, 8, 3), 7, np.uint8)
    analysis.join_people(1, 2)
    analysis.set_part(1, 2, 5, True)
    analysis.set_part(3, 1, 2, False)
    analysis.set_nudge(3, "face", 3, Nudge(dx=1))
    analysis.checks()
    analysis.mark_checked(1, analysis.checks()[0].start)
    analysis.add_drawn({i: replace(box(300, 250), manual=True) for i in range(250)}, np.full((8, 8, 3), 9, np.uint8))
    return analysis


def everything(analysis, frames=250):
    return [[(f.person, f.enabled, f.forced, f.adjust, round(f.x, 2)) for f in analysis.faces_at(i / 25)]
            for i in range(frames)], analysis.checks()


def test_undo_brings_back_exactly_what_was_there():
    analysis = busy()
    states, seen = [analysis.state()], [everything(analysis)]
    for change in (
        lambda: analysis.set_part(3, 4, 6, False), lambda: analysis.cover(1, False),
        lambda: analysis.join_people(1, 3), lambda: analysis.remove_key(3, 3), lambda: analysis.move_end(3, 0, "end", 0.5),
        lambda: analysis.remove(4), lambda: analysis.add_drawn({5: box(1)}, None), lambda: analysis.cover(3, True),
    ):
        change()
        states.append(analysis.state())
        seen.append(everything(analysis))
    for state, then in reversed([*zip(states, seen)]):
        analysis.restore(state)
        assert everything(analysis) == then
    numbers = [p.number for p in analysis.people]
    assert analysis.add_drawn({5: box(1)}, None).number > 5 and numbers == [1, 3, 4], "no number is used twice"


def test_choices_for_parts_survive_a_new_search():
    old = busy()
    found = video(person(1, 0, 250, 20, y=20), person(2, 0, 60, 101), person(3, 100, 160, 201), person(4, 0, 250, 451))
    new = join(None, found, "face", old)
    assert new.renumbered == {1: 2, 3: 4, 4: 5}
    assert shown(new, 1.5)[4] is False and shown(new, 2)[4] is True
    assert covers(new, 3)[1].person == 2 and new.keys(4) == [3]
    assert [c.done for c in new.checks() if c.person == 2] == [True, False], "only the first was looked at"
    assert not new.join_people(2, 1)


def test_hand_made_covers_stay_even_if_the_person_is_not_found_again():
    old = video(person(1, 0, 60, 100))
    old.set_part(1, 1, 5, True)
    new = join(None, video(person(1, 0, 250, 400)), "face", old)
    assert [len(covers(new, t)) for t in (1.5, 3, 4.9, 5.1)] == [1, 2, 2, 1]
    assert new.people[-1].drawn


def test_recovery_brings_everything_back_without_pictures(tmp_path):
    session = Session(tmp_path)
    try:
        vault = Vault(session.folder, session.key)
        analysis = busy()
        vault.write("video", without_pictures(analysis))
        analysis.set_part(3, 7, 8, False)
        analysis.join_people(1, 4)
        vault.write("session", choices_of(analysis))
        back = vault.read("video")
        back.restore(vault.read("session"))
        assert everything(back) == everything(analysis)
        assert back.lane(3, LOOK) == analysis.lane(3, LOOK)

        found = []
        class Look(pickle.Pickler):
            def persistent_id(self, thing):
                if isinstance(thing, np.ndarray) and thing.dtype == np.uint8:
                    found.append(thing)
        for thing in (without_pictures(analysis), choices_of(analysis)):
            Look(open(tmp_path / "x", "wb"), protocol=5).dump(thing)
        assert not found, "a picture would get into the recovery file"
    finally:
        session.end()


# --- a look for one person ---


def test_an_own_look_replaces_the_general_one(tmp_path):
    frame = np.full((240, 400, 3), 128, np.uint8)
    faces = [replace(box(60, 80), person=1), replace(box(260, 80), person=2)]
    look = [Layer(effect="cover", color="#ff0000"), Layer(effect="blur"), Layer(effect="cover", color="#00ff00", person=2)]
    out = apply_layers(frame, faces, look)
    assert out[110, 85].tolist() != [0, 255, 0] and out[110, 285].tolist() == [0, 255, 0]
    assert person_layer(look, faces[1]) is look[2] and person_layer(look, faces[0]) is look[0]
    assert layer_covers(look[0], faces[0], look) and not layer_covers(look[0], faces[1], look)
    assert not layer_covers(look[2], faces[0], look)
    assert [len(layer_areas(faces, layer, look)) for layer in look] == [1, 1, 1]
    see_through = [Layer(effect="cover"), Layer(effect="cover", opacity=0, person=2)]
    assert [is_covered(face, see_through) for face in faces] == [True, False]
    export_photo(tmp_path / "a.png", frame, None, faces, look)
    assert (load_image(tmp_path / "a.png")[0] == out).all()


def test_an_own_look_for_a_part_that_is_not_meant_leaves_the_general_one():
    chest = replace(box(60, kind="breasts"), person=1)
    look = [Layer(region="body", effect="cover"), Layer(region="genitals", effect="cover", person=1), Layer(person=1)]
    assert is_covered(chest, look) and person_layer(look, chest) is look[0]


def test_a_chest_with_two_looks_gets_a_box_on_each():
    chest = [replace(box(100, kind="breasts"), person=1), replace(box(170, kind="breasts"), person=2)]
    look = [Layer(region="body", effect="cover"), Layer(region="body", effect="blur", person=2)]
    areas = [layer_areas(chest, layer, look) for layer in look]
    assert [[face.person for face, _ in found] for found in areas] == [[1], [2]]
    assert all(found[0][1][0].w == pytest.approx(70) for found in areas)
    assert layer_areas(chest, look[0], look[:1])[0][1][0].w > 130


def test_own_looks_are_saved_and_tidied():
    own = Layer(effect="blur", person=3)
    assert Layer.from_dict(own.to_dict()) == own and Layer.from_dict(Layer().to_dict()).person is None
    for bad in ("3", True, -1, 2.0):
        with pytest.raises(ValueError):
            Layer.from_dict({**own.to_dict(), "person": bad})
    look = [Layer(), own, Layer(region="body", person=5)]
    assert general_layers(look) == [Layer()] and drop_looks(look, 3) == [look[0], look[2]]
    assert [l.person for l in join_looks(look, 1, 3)] == [None, 1, 5]
    assert [l.person for l in join_looks([*look, Layer(person=1)], 1, 3)] == [None, 5, 1]
    assert [l.person for l in renumber_looks(look, {3: 8}, "face")] == [None, 8, 5]
    assert [l.person for l in renumber_looks(look, {}, "face")] == [None, 5]


def test_the_privacy_label_goes_by_the_weakest_look():
    strong, weak = Layer(effect="cover"), Layer(effect="cover", region="eyes", person=2)
    assert privacy_level([strong, weak]) == WEAK
    assert privacy_level([Layer(), replace(strong, person=2)]) == MEDIUM
    assert privacy_level([strong, Layer(region="body", person=4)]) == STRONG


# --- speed ---


def test_many_people_and_choices_stay_fast():
    frames = 20000
    faces = {i: box(100) for i in range(frames)}
    analysis = Analysis([i / 25 for i in range(frames)], [Person(n, faces) for n in range(1, 21)], size=SIZE)
    for n in range(1, 21):
        for k in range(30):
            analysis.set_part(n, k * 20, k * 20 + 9, k % 2 == 0)
            analysis.set_nudge(n, "face", k * 20, Nudge(dx=k / 100))
    analysis.checks()

    def each(times, work):
        start = perf_counter()
        for i in range(times):
            work(i)
        return (perf_counter() - start) / times

    # Generous limits, for slow computers. It takes about a tenth of this.
    assert each(300, lambda i: analysis.faces_at(i * 2.0)) < 0.003
    assert each(20, lambda i: analysis.lane(i + 1, LOOK)) < 0.02
    assert each(1000, lambda i: analysis.state()) < 0.001
