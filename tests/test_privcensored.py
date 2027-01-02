"""Tests use drawn shapes and made-up boxes, so no real people are in the repo."""
import zipfile
from dataclasses import replace
from fractions import Fraction

import av
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from privcensored.body import BodyDetector
from privcensored.detector import Face, FaceDetector, HoldFilter, Nudge, drop_unconfirmed, mark_unsure, merge
from privcensored.effects import (
    EFFECTS, FACE_REGIONS, MEDIUM, NONE, STRONG, WEAK, Layer, apply_layers, emoji_names, privacy_level,
    _text_mask, is_covered, layer_areas, region_areas, text_runs,
)
from privcensored.tracking import Analysis, Tracker, analyse, follow_box, join
from privcensored.media import (
    VideoReader, export_photo, export_suffix, export_video, free_path, load_image, make_zip, output_path, save_image,
    shrink,
)


class FakeDetector:
    """Reports what `script(frame_number)` returns."""

    threshold, sure = 0.6, 0.75

    def __init__(self, script):
        self.script, self.calls = script, 0

    def detect_video(self, _frame, least=None):
        self.calls += 1
        return self.script(self.calls - 1)

    def look_near(self, *_):
        return None

    def confirm(self, *_):
        return True


def always(face):
    return lambda _time: [face]


@pytest.fixture
def frame():
    return np.random.default_rng(1).integers(0, 255, (240, 320, 3), np.uint8)


@pytest.fixture
def face():
    return Face.from_box(110, 60, 80, 100)


def make_video(path, frames=12, size=(320, 240), audio="aac", rate=25):
    with av.open(str(path), "w") as out:
        out.metadata["title"] = "secret title"
        out.metadata["location"] = "+03.1390+101.6869/"
        v = out.add_stream("libx264", rate=rate)
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = *size, "yuv420p"
        a = out.add_stream(audio, rate=48000) if audio else None
        for i in range(frames):
            picture = np.full((size[1], size[0], 3), (60 + i * 5) % 256, np.uint8)
            out.mux(v.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")))
        if a:
            tone = np.sin(np.arange(48000 * frames // rate) * 0.05).astype(np.float32)[None]
            sound = av.AudioFrame.from_ndarray(tone, format="fltp", layout="mono")
            sound.sample_rate, sound.pts, sound.time_base = 48000, 0, Fraction(1, 48000)
            for piece in av.AudioResampler(a.codec_context.format, a.codec_context.layout, 48000).resample(sound):
                out.mux(a.encode(piece))
            out.mux(a.encode(None))
        out.mux(v.encode(None))


# --- effects ---


@pytest.mark.parametrize("region", FACE_REGIONS)
@pytest.mark.parametrize("effect", [e for e in EFFECTS if e != "image"])
def test_effect_changes_the_face_and_nothing_far_away(frame, face, region, effect):
    before = frame.copy()
    out = apply_layers(frame, [face], [Layer(region=region, effect=effect)])
    assert np.array_equal(frame, before), "the input must not be modified"
    area = region_areas(face, Layer(region=region, effect=effect))[0]
    assert (out[int(area.cy), int(area.cx)] != frame[int(area.cy), int(area.cx)]).any() or (
        out[int(area.cy) - 3 : int(area.cy) + 3, int(area.cx) - 3 : int(area.cx) + 3]
        != frame[int(area.cy) - 3 : int(area.cy) + 3, int(area.cx) - 3 : int(area.cx) + 3]
    ).any()
    assert np.array_equal(out[:20, :40], frame[:20, :40])


@pytest.mark.parametrize("layer", [Layer(effect="cover"), Layer(effect="glitch")])
def test_strong_styles_keep_no_face_pixels(face, layer):
    """Two different faces must give the same result inside the cover."""
    dark, light = np.zeros((240, 320, 3), np.uint8), np.full((240, 320, 3), 255, np.uint8)
    inside = np.s_[62:158, 112:188]
    a = apply_layers(dark, [face], [layer], 0.5)
    b = apply_layers(light, [face], [layer], 0.5)
    assert np.array_equal(a[inside], b[inside])


def test_skipped_face_is_untouched(frame, face):
    face.enabled = False
    assert np.array_equal(apply_layers(frame, [face], [Layer()]), frame)


def test_faces_at_the_edge_do_not_crash(frame):
    faces = [Face.from_box(-30, -30, 60, 80), Face.from_box(300, 200, 60, 80), Face.from_box(900, 900, 5, 5)]
    for effect in ("mosaic", "cover", "glitch", "emoji", "blur"):
        apply_layers(frame, faces, [Layer(effect=effect, rotate=30)])


def test_mosaic_amount_scales_with_the_face():
    def colours(size):
        noise = np.random.default_rng(2).integers(0, 255, (900, 900, 3), np.uint8)
        out = apply_layers(noise, [Face.from_box(150, 150, size, size)], [Layer(blocks=6)])
        c = 150 + size // 2
        patch = out[c - size // 2 : c + size // 2, c - size // 2 : c + size // 2]
        return len(np.unique(patch.reshape(-1, 3), axis=0))

    assert abs(colours(60) - colours(480)) <= 30


def test_unreliable_eyes_fall_back_to_the_whole_face(face):
    face.points[1] = face.points[0] + 1  # eyes on top of each other
    bar = region_areas(face, Layer(region="eyes", effect="cover"))[0]
    assert bar.h > face.h


def test_bar_text_and_opacity(frame, face):
    plain = apply_layers(frame, [face], [Layer(region="eyes", effect="cover")])
    text = apply_layers(frame, [face], [Layer(region="eyes", effect="cover", text="CENSORED")])
    half = apply_layers(frame, [face], [Layer(region="eyes", effect="cover", opacity=50)])
    clear = apply_layers(frame, [face], [Layer(region="eyes", effect="cover", opacity=0)])
    assert (plain != text).any() and (plain != half).any()
    assert np.array_equal(clear, frame)


def test_privacy_levels():
    assert privacy_level([]) == NONE
    assert privacy_level([Layer(effect="cover")]) == STRONG
    assert privacy_level([Layer(effect="cover", opacity=90)]) == WEAK
    assert privacy_level([Layer(blocks=8)]) == MEDIUM
    assert privacy_level([Layer(blocks=30)]) == WEAK
    assert privacy_level([Layer(region="eyes", effect="cover")]) == WEAK
    assert privacy_level([Layer(effect="glitch", glitch_mode="real")]) == WEAK
    assert privacy_level([Layer(effect="emoji", emoji="1f600")]) == STRONG
    assert privacy_level([Layer(effect="emoji", emoji="2b50")]) == WEAK  # a star has gaps


def test_preset_round_trip_and_bad_data():
    layer = Layer(effect="cover", text="HI", opacity=40)
    assert Layer.from_dict(layer.to_dict()) == layer
    assert Layer.from_dict({"text": "x", "blocks": "many", "unknown": 1}).blocks == 8
    with pytest.raises(ValueError):
        Layer.from_dict({"effect": "nope"})


def test_emoji_are_bundled():
    assert len(emoji_names()) >= 15


# --- detection ---


def test_detector_loads_and_blank_picture_has_no_faces():
    assert FaceDetector().detect_photo(np.zeros((300, 400, 3), np.uint8)) == []


def test_merge_keeps_the_most_confident():
    a, b = Face.from_box(10, 10, 50, 50), Face.from_box(12, 12, 50, 50)
    a.score, b.score = 0.7, 0.9
    assert merge([a, b]) == [b]


def test_large_unsure_match_needs_a_second_opinion():
    zoomed, small = Face.from_box(100, 100, 200, 250), Face.from_box(105, 105, 190, 240)
    zoomed.score, zoomed.seen, small.score, small.seen = 0.7, 200, 0.7, 75
    assert drop_unconfirmed([zoomed]) == []
    assert drop_unconfirmed([zoomed, small]) == [zoomed, small]
    zoomed.score = 0.95
    assert drop_unconfirmed([zoomed]) == [zoomed]


def test_hold_covers_short_dropouts_then_lets_go(face):
    hold = HoldFilter(0.4)
    hold.update([face], 0.0)
    assert hold.update([], 0.2) == [face]
    assert hold.update([], 0.9) == []


# --- images ---


def test_photo_metadata_and_orientation(tmp_path):
    source, target = tmp_path / "in.jpg", tmp_path / "out.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated
    exif[0x010F] = "SecretPhone"
    exif.get_ifd(0x8825)[1] = "N"
    Image.new("RGB", (80, 40), "red").save(source, exif=exif)
    pixels, alpha = load_image(source)
    assert pixels.shape[:2] == (80, 40) and alpha is None
    save_image(target, pixels)
    assert b"SecretPhone" not in target.read_bytes()
    with Image.open(target) as result:
        assert not result.getexif()


def test_transparency_is_kept(tmp_path):
    source, target = tmp_path / "in.png", tmp_path / "out.png"
    Image.new("RGBA", (30, 30), (255, 0, 0, 90)).save(source)
    save_image(target, *load_image(source))
    with Image.open(target) as result:
        assert result.getpixel((5, 5)) == (255, 0, 0, 90)


def test_output_never_reuses_a_name(tmp_path):
    first = output_path("a/clip.mov", tmp_path, ".mp4")
    assert first.name == "clip_censored.mp4"
    first.touch()
    assert output_path("a/clip.mov", tmp_path, ".mp4").name == "clip_censored_2.mp4"


# --- videos ---


@pytest.mark.parametrize("name,audio", [("a.mp4", "aac"), ("b.mkv", "flac"), ("c.mp4", None)])
def test_video_export(tmp_path, face, name, audio):
    source, target = tmp_path / name, tmp_path / "out.mp4"
    make_video(source, audio=audio)
    before = source.read_bytes()
    black = [Layer(effect="cover")]
    # Dropouts at the start and in the middle must stay covered.
    analysis = analyse(source, FakeDetector(lambda i: [] if i in (0, 1, 5, 6) else [face]))
    counts = export_video(source, target, black, analysis.faces_at)
    assert counts == (12, 12)
    assert source.read_bytes() == before
    with av.open(str(target)) as result:
        assert len(result.streams.audio) == (1 if audio else 0)
        assert "secret title" not in str(result.metadata)
        frames = [f.to_ndarray(format="bgr24") for f in result.decode(video=0)]
    assert len(frames) == 12
    for picture in frames:
        assert picture[110, 150].max() < 12, "face must be black"
        assert picture[5, 5].min() > 40, "background must stay"
    assert b"101.6869" not in target.read_bytes()
    assert not list(tmp_path.glob("*.partial*"))


def test_failure_leave_no_file(tmp_path, face):
    source = tmp_path / "in.mp4"
    make_video(source)

    def broken(_time):
        raise RuntimeError("tracking crashed")

    with pytest.raises(RuntimeError):
        export_video(source, tmp_path / "out.mp4", [Layer()], broken)
    assert [p.name for p in tmp_path.iterdir()] == ["in.mp4"]


def test_never_overwrites_the_original(tmp_path, face):
    source = tmp_path / "in.mp4"
    make_video(source)
    with pytest.raises(ValueError):
        export_video(source, source, [Layer()], always(face))


def test_mov_and_gif_and_sizes(tmp_path, face):
    source = tmp_path / "in.mp4"
    make_video(source, frames=25, size=(640, 480))
    export_video(source, tmp_path / "a.mov", [Layer(effect="cover")], always(face), 360)
    with av.open(str(tmp_path / "a.mov")) as result:
        stream = result.streams.video[0].codec_context
        assert (stream.width, stream.height) == (480, 360) and result.streams.audio
    export_video(source, tmp_path / "small.mp4", [Layer()], always(face), 1080)
    with av.open(str(tmp_path / "small.mp4")) as result:
        assert result.streams.video[0].codec_context.height == 480, "never enlarge"
    counts = export_video(source, tmp_path / "a.gif", [Layer(effect="cover")], always(face), 360)
    assert counts[0] == pytest.approx(15, abs=1)
    with Image.open(tmp_path / "a.gif") as result:
        assert result.size == (480, 360) and result.n_frames >= 14
        assert max(result.convert("RGB").getpixel((112, 82))) < 25


def test_photo_formats_and_moving_glitch(tmp_path, frame, face):
    glitch, frozen = [Layer(effect="glitch")], [Layer(effect="glitch", moving=0)]
    assert export_suffix("a.jpg", glitch, ".mov", ".png") == ".gif"
    assert export_suffix("a.jpg", frozen, ".mov", ".png") == ".png"
    assert export_suffix("a.mkv", glitch, ".mov", ".png") == ".mov"
    export_photo(tmp_path / "a.gif", frame, None, [face], glitch)
    with Image.open(tmp_path / "a.gif") as result:
        assert result.n_frames == 24 and result.info.get("loop") == 0
        one = np.asarray(result.convert("RGB"))
        result.seek(5)
        assert (np.asarray(result.convert("RGB")) != one).any()
    for kind, name in ((".png", "PNG"), (".jpeg", "JPEG"), (".jpg", "JPEG")):
        export_photo(tmp_path / f"b{kind}", frame, None, [face], [Layer()])
        with Image.open(tmp_path / f"b{kind}") as result:
            assert result.format == name


def test_zip_holds_every_file(tmp_path):
    files = [tmp_path / "a.png", tmp_path / "b.mp4"]
    for file in files:
        file.write_bytes(b"data")
    make_zip(files, tmp_path / "all.zip")
    assert zipfile.ZipFile(tmp_path / "all.zip").namelist() == ["a.png", "b.mp4"]


# --- shape and tilt of bars ---


def turned(face, degrees):
    a = np.radians(degrees)
    spin = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    face.points = ((face.points - face.centre) @ spin + face.centre).astype(np.float32)
    face.turn = a
    return face


def test_bars_are_wide_and_thin(face):
    for region in ("eyes", "mouth"):
        bar = region_areas(face, Layer(region=region, effect="cover"))[0]
        assert 3 < bar.w / bar.h < 5


@pytest.mark.parametrize("degrees", [-150, -90, -40, 0, 25, 90, 170])
def test_bars_follow_the_tilt(face, degrees):
    face = turned(face, degrees)
    for region in ("eyes", "mouth"):
        bar = region_areas(face, Layer(region=region, effect="cover"))[0]
        assert np.degrees(bar.angle) == pytest.approx(degrees, abs=1)


def test_mouth_bar_uses_the_mouth_not_the_eyes(face):
    face.points[4][1] += 8  # crooked mouth
    mouth = region_areas(face, Layer(region="mouth", effect="cover"))[0]
    eyes = region_areas(face, Layer(region="eyes", effect="cover"))[0]
    assert mouth.angle > 0.15 and eyes.angle == pytest.approx(0)


def test_own_image_is_cut_to_a_square(tmp_path, frame, face):
    path = tmp_path / "wide.png"
    Image.new("RGB", (300, 100), "lime").save(path)
    from privcensored.effects import load_picture

    assert load_picture(path).shape == (100, 100, 4)
    layer = Layer(effect="image", image_path=str(path))
    assert apply_layers(frame, [face], [layer])[110, 150].tolist() == [0, 255, 0]
    assert privacy_level([layer]) == STRONG


# --- tracking ---


def track(script, frames=50, fps=25, pictures=None):
    tracker = Tracker(FakeDetector(script))
    blank = np.zeros((360, 640, 3), np.uint8)
    for i in range(frames):
        tracker.add_frame(i / fps, pictures(i) if pictures else blank)
    return tracker.finish()


def walking(i, start=100, speed=4, y=100):
    face = Face.from_box(start + i * speed, y, 50, 60)
    face.score = 0.9
    return face


def test_gap_is_filled_and_cover_starts_early():
    analysis = track(lambda i: [walking(i)] if 10 <= i < 20 or 30 <= i < 40 else [])
    assert len(analysis.people) == 1, "one person before and after the gap"
    person = analysis.people[0]
    assert person.first == 0 and person.last == 49  # half a second of margin, cut at the ends
    middle = person.faces[25]
    assert middle.centre[0] == pytest.approx(walking(25).centre[0], abs=2)


def test_two_people_keep_their_numbers():
    analysis = track(lambda i: [walking(i), walking(i, 500, -4, 200)])
    assert [len(p.faces) for p in analysis.people] == [50, 50]
    analysis.visible = frozenset({1})
    faces = {f.person: f.enabled for f in analysis.faces_at(1.0)}
    assert faces == {1: False, 2: True}


def test_weak_matches_only_continue_a_track():
    def script(i):
        face = walking(i)
        face.score = 0.9 if i < 10 else 0.4
        noise = walking(0, 400, 0, 250)
        noise.score = 0.4
        return [face, noise]

    analysis = track(script)
    assert len(analysis.people) == 1
    assert sum(f.score > 0 for f in analysis.people[0].faces.values()) == 50


def test_new_scene_starts_new_people():
    """Someone left visible must not pass that on to the next scene."""
    def picture(i):
        return np.full((360, 640, 3), 20 if i < 25 else 200, np.uint8)

    analysis = track(lambda i: [walking(0)], pictures=picture)
    assert analysis.cuts == [25] and len(analysis.people) == 2
    assert analysis.people[0].last == 24 and analysis.people[1].first == 25


def test_choices_survive_a_new_search():
    old = track(lambda i: [walking(i), walking(i, 500, -4, 200)])
    old.visible = frozenset({2})
    drawn = old.add_drawn({3: walking(3)}, None)
    new = track(lambda i: [walking(i, 300, 1, 20), walking(i), walking(i, 500, -4, 200)])
    new.adopt(old)
    kept = [p for p in new.people if p.number in new.visible]
    assert len(kept) == 1 and kept[0].faces[0].y == pytest.approx(200, abs=3)
    assert new.people[-1].drawn and new.people[-1].faces == drawn.faces


def test_drawn_box_follows_the_picture(tmp_path):
    rng = np.random.default_rng(3)
    import cv2

    texture = cv2.resize(rng.integers(0, 255, (12, 12, 3), np.uint8), (80, 80), interpolation=cv2.INTER_CUBIC)
    path = tmp_path / "move.mp4"
    with av.open(str(path), "w") as out:
        v = out.add_stream("libx264", rate=25)
        cc = v.codec_context
        cc.width, cc.height, cc.pix_fmt = 480, 240, "yuv420p"
        for i in range(50):
            picture = np.full((240, 480, 3), 90, np.uint8)
            picture[80:160, 40 + i * 4 : 120 + i * 4] = texture
            out.mux(v.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")))
        out.mux(v.encode(None))
    analysis = analyse(path, FakeDetector(lambda i: []))
    faces, thumb = follow_box(path, analysis, 1.0, (140, 80, 80, 80))
    assert thumb is not None
    for i in (0, 25, 49):
        assert faces[i].centre[0] == pytest.approx(80 + i * 4, abs=6)
        assert faces[i].manual


def test_removed_drawn_box_is_gone():
    analysis = Analysis([0.0], [])
    number = analysis.add_drawn({0: walking(0)}, None).number
    analysis.remove(number)
    assert analysis.faces_at(0.0) == []


# --- text in other languages ---


def test_text_is_split_by_language():
    assert text_runs("CENSORED 打码", "Impact") == [("CENSORED ", "Impact"), ("打码", "chinese")]
    assert text_runs("秘密です", "Impact") == [("秘密です", "japanese")]
    assert text_runs("비밀", "Impact") == [("비밀", "korean")]


@pytest.mark.parametrize("text", ["已打码", "モザイク", "검열됨", "OK 秘密 비밀", "é ñ Ж"])
def test_every_language_draws_real_letters(text):
    missing = _text_mask("\U0010fffd" * len(text), "Arial Bold", 60, 400, 80)
    drawn = _text_mask(text, "Arial Bold", 60, 400, 80)
    assert drawn.max() > 0.9 and (drawn != missing).any()
    rows, columns = np.where(drawn > 0.5)
    assert abs((rows.min() + rows.max()) / 2 - 40) < 5, "centred up and down"
    assert abs((columns.min() + columns.max()) / 2 - 200) < 8, "centred across"


# --- changes by hand, body parts and doubtful faces ---


def test_unsure_eyes_cover_the_whole_face(face):
    import copy

    other = copy.deepcopy(face)
    other.points = other.points + [0, 45]  # nearly as good, eyes elsewhere
    face.score, other.score = 0.8, 0.78
    mark_unsure([face], [face, other])
    assert face.unsure and region_areas(face, Layer(region="eyes", effect="cover"))[0].h > face.h
    other.score = 0.6
    mark_unsure([face], [face, other])
    assert not face.unsure


def test_padded_video_frames_are_readable(tmp_path):
    """Widths the decoder pads used to crash the preview."""
    path = tmp_path / "odd.mp4"
    make_video(path, size=(606, 340))
    frame = VideoReader(path).frame_at(0.1)
    assert frame.shape == (340, 606, 3) and frame.flags["C_CONTIGUOUS"]


def test_nudge_moves_along_the_heads_tilt(face):
    layer = Layer(region="eyes", effect="cover")
    before = region_areas(face, layer)[0]
    face.adjust = {"eyes": Nudge(dx=0.5, sx=2, sy=0.5, turn=0.3), "mouth": Nudge(dy=9)}
    after = region_areas(face, layer)[0]
    assert after.cx - before.cx == pytest.approx(0.5 * face.box_w) and after.cy == pytest.approx(before.cy)
    assert (after.w, after.h) == (pytest.approx(before.w * 2), pytest.approx(before.h / 2))
    assert after.angle == pytest.approx(before.angle + 0.3)


def test_nudge_in_a_video_covers_all_then_glides():
    analysis = track(lambda i: [walking(i)])
    analysis.set_nudge(1, "face", 0.4, Nudge(dx=1.0))
    assert [analysis.faces_at(t)[0].adjust["face"].dx for t in (0.0, 1.9)] == [1.0, 1.0]
    analysis.set_nudge(1, "face", 1.2, Nudge(dx=2.0))
    assert analysis.faces_at(0.8)[0].adjust["face"].dx == pytest.approx(1.5)


def test_undo_state_is_not_touched_by_later_changes():
    analysis = track(lambda i: [walking(i)])
    state = analysis.state()
    analysis.set_nudge(1, "face", 0.4, Nudge(dx=1.0))
    analysis.visible = analysis.visible | {1}
    analysis.add_drawn({0: walking(0)}, None)
    analysis.restore(state)
    face, = analysis.faces_at(0.0)
    assert face.enabled and not face.adjust


def part(kind, x=100):
    face = Face.from_box(x, 60, 40, 40)
    face.kind, face.score = kind, 0.7
    face.manual = False
    return face


def test_layers_only_cover_their_own_kind(frame, face):
    breast, chest = part("breasts", 230), part("male_chest", 20)
    everything = [face, breast, chest]
    only_face = apply_layers(frame, everything, [Layer(effect="cover")])
    only_body = apply_layers(frame, everything, [Layer(region="body", effect="cover")])
    only_genitals = apply_layers(frame, everything, [Layer(region="genitals", effect="cover")])
    assert only_face[110, 150].max() == 0 and np.array_equal(only_face[80, 250], frame[80, 250])
    assert only_body[80, 250].max() == 0 and np.array_equal(only_body[110, 150], frame[110, 150])
    assert np.array_equal(only_body[80, 40], frame[80, 40]), "a bare male chest needs its own layer"
    assert np.array_equal(only_genitals, frame)
    assert privacy_level([Layer(region="body", effect="cover")]) == NONE


def test_body_model_ignores_an_ordinary_picture():
    detector = BodyDetector()
    noise = np.random.default_rng(5).integers(90, 140, (400, 600, 3), np.uint8)
    assert detector.detect_photo(noise) == []


def test_body_parts_join_the_people_of_a_video():
    faces = track(lambda i: [walking(i)])
    faces.visible = frozenset({1})
    parts = track(lambda i: [part("breasts", 100 + i), part("breasts", 170 + i), part("genitals", 135 + i)])
    result = join(join(None, faces, "face"), parts, "body")
    result.visible = frozenset({1})
    assert result.searched == {"face", "body"} and [p.kind for p in result.people].count("breasts") == 2
    assert len({p.number for p in result.people}) == 4 and result.visible == {1}


def chest(x, kind="breasts", person=1, w=60):
    face = Face.from_box(x, 100, w, 50)
    face.kind, face.score, face.person = kind, 0.7, person
    return face


def test_one_box_covers_both_breasts():
    blank = np.full((300, 500, 3), 200, np.uint8)
    pair = [chest(150, person=1), chest(220, person=2)]
    layer = Layer(region="body", effect="cover")
    (owner, areas), = layer_areas(pair, layer)
    assert owner.person == 1 and len(areas) == 1
    out = apply_layers(blank, pair, [layer])
    assert out[100:150, 150:280].max() == 0, "both, and the gap between them"
    pair[1].enabled = False
    assert apply_layers(blank, pair, [layer])[125, 262].min() == 200, "one side can be uncovered"


def test_box_reaches_a_breast_that_was_not_found():
    blank = np.full((300, 500, 3), 200, np.uint8)
    out = apply_layers(blank, [chest(200)], [Layer(region="body", effect="cover")])
    assert out[125, 160].max() == 0 and out[125, 300].max() == 0


def test_nipple_style_is_small_and_each_style_is_separate():
    pair = [chest(150, person=1), chest(220, person=2)]
    small = layer_areas(pair, Layer(region="breasts", effect="cover", chest="nipples"))
    each = layer_areas(pair, Layer(region="breasts", effect="cover", chest="each"))
    assert len(small) == len(each) == 2
    assert all(a[0].w < 0.7 * 60 for _, a in small) and all(a[0].w > 60 for _, a in each)


def test_mislabelled_chest_is_covered_unless_clearly_male():
    woman, man, unknown = (chest(200, "male_chest") for _ in range(3))
    BodyDetector._settle([woman], [(230, 40, 0.4, 0.5)])
    BodyDetector._settle([man], [(230, 40, 0.2, 0.8)])
    BodyDetector._settle([unknown], [])
    assert [p.kind for p in (woman, man, unknown)] == ["breasts", "male_chest", "breasts"]


def test_chest_label_may_flip_between_video_frames():
    analysis = track(lambda i: [chest(100 + i, "breasts" if i % 3 == 0 else "male_chest")])
    assert len(analysis.people) == 1 and analysis.people[0].kind == "breasts"


# --- losing sight of a face, and things that are not faces ---


def moving_texture(i):
    import cv2

    rng = np.random.default_rng(3)
    texture = cv2.resize(rng.integers(0, 255, (12, 12, 3), np.uint8), (60, 60), interpolation=cv2.INTER_CUBIC)
    picture = np.full((240, 480, 3), 90, np.uint8)
    picture[90:150, 60 + i * 2 : 120 + i * 2] = texture
    return picture


def test_cover_follows_a_face_after_detection_is_lost():
    def seen(i):
        face = Face.from_box(60 + i * 2, 90, 60, 60)
        face.score = 0.9
        return [face] if 40 <= i < 50 else []

    analysis = track(seen, frames=140, pictures=moving_texture)
    person, = analysis.people
    for i in (5, 20, 70, 100):  # up to two seconds before and after
        assert person.faces[i].centre[0] == pytest.approx(90 + i * 2, abs=8)
    assert 135 not in person.faces, "but not forever"


def test_a_match_the_second_model_rejects_is_dropped():
    class Doubting(FakeDetector):
        def confirm(self, *_):
            return False

    tracker = Tracker(Doubting(lambda i: [walking(i)]))
    for i in range(30):
        tracker.add_frame(i / 25, np.zeros((240, 480, 3), np.uint8))
    assert tracker.finish().people == []


def test_confirm_asks_the_other_model(monkeypatch, frame, face):
    detector = FaceDetector()
    monkeypatch.setattr(detector, "_scan_center", lambda *_: [])
    assert not detector.confirm(frame, face)
    face.second = 0.8
    assert detector.confirm(frame, face)


def test_seen_times_leave_out_the_margins():
    analysis = track(lambda i: [walking(i)] if 20 <= i <= 30 else [])
    person, = analysis.people
    assert person.seen == (20, 30) and person.first < 20 and person.last > 30


# --- covers must not blow up ---


def largest(person, region="eyes"):
    layer = Layer(region=region, effect="cover")
    return max(a.w * a.h for f in person.faces.values() for a in region_areas(f, layer))


def test_one_giant_match_does_not_fill_the_screen():
    def script(i):
        face = walking(i)
        if i in (20, 21, 33):
            face = Face.from_box(face.x - 200, face.y - 200, 450, 460)
            face.score = 0.9
        return [face]

    analysis = track(script)
    normal = region_areas(walking(0), Layer(region="eyes", effect="cover"))[0]
    assert max(largest(p) for p in analysis.people if len(p.faces) > 10) < 2 * normal.w * normal.h


def test_unclear_eyes_in_some_frames_keep_the_bar_a_bar():
    def script(i):
        face = walking(i)
        if i % 3 == 0:
            face.points[:] = face.points[0]  # all points in one place
        return [face]

    person, = track(script).people
    for i, face in person.faces.items():
        bar, = region_areas(face, Layer(region="eyes", effect="cover"))
        assert bar.w > 3 * bar.h, i
    assert person.faces[24].points[0] == pytest.approx(walking(24).points[0], abs=3)


def test_following_never_grows_the_cover_much(monkeypatch):
    import privcensored.tracking as tracking

    monkeypatch.setattr(tracking, "_flow_step", lambda _a, _b, box: box * [1, 1, 1.05, 1.05])

    def seen(i):
        face = Face.from_box(200, 90, 60, 60)
        face.score = 0.9
        return [face] if i < 10 else []

    person, = track(seen, frames=100).people
    assert max(f.box_w for f in person.faces.values()) < 60 * 1.6


def test_searches_join_in_any_order_and_keep_choices():
    faces, parts = (track(lambda i: [walking(i)]) for _ in range(2))
    parts = track(lambda i: [part("breasts", 100 + i)])
    first = join(None, parts, "body")
    assert first.searched == {"body"}
    first.visible = frozenset({1})
    both = join(first, faces, "face")
    assert [p.kind for p in both.people] == ["breasts", "face"] and both.visible == {1}
    again = join(None, track(lambda i: [part("breasts", 100 + i)]), "body", earlier=both)
    assert again.visible == {1}


def test_examining_fewer_frames_still_covers_all():
    tracker = Tracker(FakeDetector(lambda _: []))
    tracker.detector.script = lambda _: [walking(len(tracker.times) - 1)]
    blank = np.zeros((360, 640, 3), np.uint8)
    for i in range(60):
        time = i / 30
        if tracker.due(time, 10):
            tracker.add_frame(time, blank)
        else:
            tracker.skip_frame(time)
    analysis = tracker.finish()
    assert tracker.detector.calls < 40
    for i in range(60):
        face, = analysis.faces_at(i / 30)
        assert face.centre[0] == pytest.approx(walking(i).centre[0], abs=3)


def test_searches_share_detectors_within_the_power_limit():
    from privcensored.power import slots
    from privcensored.tracking import _SharedDetectors

    made, before = [], slots.limit
    make = lambda: made.append(1) or object()
    shared = _SharedDetectors()
    try:
        slots.set_limit(2)
        shared.join()
        for _ in range(5):
            with shared.borrow(make), shared.borrow(make):
                pass
        assert len(made) == 2
        slots.set_limit(1)
        with shared.borrow(make):
            assert not shared._idle
        shared.leave()
        assert not shared._idle
    finally:
        slots.set_limit(before)


def test_looking_ahead_keeps_every_frame_in_order(tmp_path):
    from privcensored.tracking import SearchSetup, search_video

    path = tmp_path / "a.mp4"
    make_video(path, frames=30)
    for setup in (SearchSetup(12, True), SearchSetup(0)):
        found = search_video(path, "face", 0.6, setup)
        assert len(found.times) == 30 and found.times == sorted(found.times)


def test_power_levels():
    from privcensored.power import searches_for

    assert [searches_for(n) for n in (1, 4, 8, 16)] == [1, 2, 3, 4]


@pytest.fixture
def card(monkeypatch):
    """The real helper process. Without a graphics card it calculates on the processor."""
    from privcensored import engine

    monkeypatch.setattr(engine, "_result", engine.GpuTest(True, "pretend", 0))
    monkeypatch.setattr(engine, "CARDS", ({"openvino": "CPU"},))
    monkeypatch.setattr(engine, "_cards", {})
    yield engine
    for one in engine._cards.values():
        one.close()


def test_the_graphics_card_works_in_its_own_process(card):
    blob, right = card.reference("nudenet_640m")
    net = card.Net("nudenet_640m.onnx", gpu=True)
    helper = net._card
    assert np.abs(card.summary(net.run(blob, whole=True)) - right).max() < 0.05
    assert helper._process.poll() is None and not helper.failed and helper._loaded == {"nudenet_640m.onnx"}
    assert card.Net("centerface.onnx", gpu=True)._card is helper, "one helper for all searches"
    small = np.zeros((1, 3, 640, 640), np.float32)
    assert len(card.Net("centerface.onnx", gpu=True).run(small, whole=True)) == 4


def test_a_crashing_graphics_driver_does_not_stop_a_search(card):
    blob, right = card.reference("nudenet_640m")
    net = card.Net("nudenet_640m.onnx", gpu=True)
    net.run(blob, whole=True)
    net._card._process.kill()
    assert np.abs(card.summary(net.run(blob, whole=True)) - right).max() < 0.15
    assert net._card.failed and card.Net("nudenet_320n.onnx", gpu=True)._card.failed, "not tried again and again"
    card.forget_gpu_test()  # the user turns it on again
    assert not card._cards


def test_no_graphics_card_falls_back_to_the_processor(card, monkeypatch):
    monkeypatch.setattr(card, "CARDS", ({"openvino": "NO SUCH CARD"},))
    net = card.Net("centerface.onnx", gpu=True)
    assert len(net.run(np.zeros((1, 3, 64, 64), np.float32), whole=True)) == 4 and net._card.failed


def test_searches_do_not_wait_for_a_busy_or_stuck_graphics_card(card):
    import time

    net = card.Net("centerface.onnx", gpu=True)
    blob = np.zeros((1, 3, 640, 640), np.float32)
    with net._card._free:  # another search is loading a model
        start = time.perf_counter()
        assert net._card.run("centerface.onnx", blob) is None and time.perf_counter() - start < 0.05
        assert len(net.run(blob, whole=True)) == 4


def test_the_helper_ends_with_the_app(card):
    net = card.Net("centerface.onnx", gpu=True)
    net.run(np.zeros((1, 3, 640, 640), np.float32), whole=True)
    process = net._card._process
    process.stdin.close()  # what happens when the app is gone
    assert process.wait(10) == 0


def test_body_parts_need_to_be_seen_from_several_distances(monkeypatch):
    detector, part = BodyDetector(), Face.from_box(100, 100, 50, 50)
    part.kind = "breasts"
    views = {}
    monkeypatch.setattr(detector, "_big_failed", True)
    monkeypatch.setattr(detector, "_view", lambda frame, part, zoom, mirror, net=None: views[zoom])
    views.update({2: 0.0, 3: 0.3, 4.5: 0.7, 7: 0.7})
    assert detector.confirm(None, part)
    views.update({2: 0.7, 3: 0.4, 4.5: 0.0, 7: 0.0})
    assert not detector.confirm(None, part), "only recognised close up"


def test_a_foot_is_not_a_body_part():
    box, feet = np.array([50.0, 50, 20, 20]), np.array([[51.0, 50, 20, 22]])
    assert BodyDetector._harmless(box, 0.3, feet, np.array([0.6]))
    assert not BodyDetector._harmless(box, 0.6, feet, np.array([0.6]))
    assert not BodyDetector._harmless(box, 0.3, feet + [[100, 0, 0, 0]], np.array([0.6]))


def test_a_broken_big_model_is_ignored(monkeypatch, tmp_path):
    from privcensored import body, engine

    (tmp_path / body.BIG_MODEL).write_bytes(b"not a model")
    detector = BodyDetector()
    for module in (body, engine):
        monkeypatch.setattr(module, "MODELS", tmp_path)
    detector._big_failed = False
    part = Face.from_box(20, 20, 20, 20)
    part.kind = "breasts"
    assert body.has_big_model() and detector._ask_big_model(np.zeros((80, 80, 3), np.uint8), part) is None
    assert detector._big_failed



def test_the_large_model_is_shipped_and_optional():
    from privcensored.body import has_big_model

    assert has_big_model()
    blank = np.full((240, 320, 3), 120, np.uint8)
    detector = BodyDetector(large=True)
    assert detector.detect_photo(blank) == [] and not detector._big_failed
    assert BodyDetector()._big_failed, "the small model is the default"


def test_the_fast_engine_never_calls_home():
    """OpenVINO brings a package that reports usage. The app must keep it out."""
    import subprocess, sys

    code = (
        "import socket, sys\n"
        "def no(*a, **k): raise SystemExit('network used')\n"
        "socket.getaddrinfo = socket.socket.connect = no\n"
        "from privcensored import engine\n"
        "import numpy as np\n"
        "engine.Net('nudenet_640m.onnx').run(np.zeros((1, 3, 640, 640), np.float32))\n"
        "assert sys.modules.get('openvino_telemetry') is None\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_all_ways_to_run_a_model_agree(monkeypatch):
    from privcensored import engine

    for name in ("nudenet_640m",):
        blob, right = engine.reference(name)
        assert right.max() > 0.5, "the reference must contain something to recognise"
        for streams in (True, False):
            net = engine.Net(name + ".onnx", streams=streams)
            assert net._fast and np.abs(engine.summary(net.run(blob)) - right).max() < 0.15


def test_an_engine_with_wrong_answers_is_not_used(monkeypatch):
    from privcensored import engine

    real = engine._FastModel.run
    monkeypatch.setattr(engine._FastModel, "_loaded", {})
    monkeypatch.setattr(engine._FastModel, "run", lambda self, blob: [a * 0 for a in real(self, blob)])
    net = engine.Net("nudenet_640m.onnx")
    blob, right = engine.reference("nudenet_640m")
    assert net._fast is None and np.abs(engine.summary(net.run(blob)) - right).max() < 0.01


def test_the_graphics_card_test_reports_progress(monkeypatch):
    from privcensored import engine

    seen = []
    monkeypatch.setattr(engine, "_result", None)
    result = engine.gpu_test(lambda done, text: seen.append(done))
    assert not result.usable or result.card in range(len(engine.CARDS))
    assert seen[0] == 0 and seen[-1] == 1 and seen == sorted(seen) and len(seen) > 10


def test_eyes_and_mouth_together_draw_the_same_as_two_covers(frame, face):
    both = apply_layers(frame, [face], [Layer(region="both", effect="cover")])
    apart = apply_layers(frame, [face], [Layer(region=r, effect="cover") for r in ("eyes", "mouth")])
    assert np.array_equal(both, apart) and not np.array_equal(both, frame)
    assert len(region_areas(face, Layer(region="both", effect="cover"))) == 2


def test_urgent_photos_go_first():
    """The open photo must not wait for the others in the list."""
    import threading

    from privcensored.ui.photo_workers import _QueueWorker

    seen, started, go = [], threading.Event(), threading.Event()

    class Worker(_QueueWorker):
        def work(self, thing):
            seen.append(thing)
            started.set()
            go.wait(5)

    worker = Worker()
    worker.ask(["a", "b", "c"])
    assert started.wait(5)
    worker.ask(["c", "a", "b"])  # the user opened c; a is running, so not twice
    go.set()
    for _ in range(500):
        if not worker.busy:
            break
        threading.Event().wait(0.01)
    worker.end()
    assert seen == ["a", "c", "b"] and worker.isFinished()


@pytest.mark.parametrize("ending", ("crash", "freeze", "normal"))
def test_a_crash_is_reported_with_its_place(tmp_path, monkeypatch, ending):
    """The app's own process dies hard. The one around it must tell why."""
    import sys

    from privcensored import report
    from privcensored.ui import report_window

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    shown = []
    monkeypatch.setattr(report_window, "show_crash", lambda reason, log, kept: shown.append((reason, log)))
    end = {
        "crash": "def broken_place(): faulthandler._sigsegv()\nbroken_place()",
        "freeze": "report.FROZEN_SECONDS = 1\nreport.still_alive()\n"
                  "def stuck_place(): time.sleep(2)\nstuck_place()\nos._exit(1)",
        "normal": "report.end_log()",
    }[ending]
    code = f"import faulthandler, os, time\nfrom privcensored import report\nreport.start_log()\nreport.note('step one')\n{end}"
    report.run_and_watch([sys.executable, "-c", code])
    if ending == "normal":
        assert not shown and not report.reports()
        return
    (reason, log), = shown
    assert "step one" in log and ("broken_place" if ending == "crash" else "stuck_place") in log
    assert (ending == "freeze") == ("stopped responding" in reason)
    assert len(report.reports()) == 1


def test_reports_leave_out_the_users_name():
    from privcensored.report import private

    home = str(Path.home())
    assert private(f"{home}/pictures/x.jpg") == "~/pictures/x.jpg"


def test_the_recovery_files_tell_nothing_without_the_key(tmp_path):
    from privcensored.recovery import Session, Vault

    session = Session(tmp_path)
    vault = Vault(session.folder, session.key)
    secret = {"path": Path("/home/me/holiday-with-anna.jpg"), "layers": ["mosaic"] * 50}
    vault.write("session", secret)
    raw = (session.folder / "session").read_bytes()
    assert b"anna" not in raw and b"mosaic" not in raw and session.key not in raw
    assert vault.read("session") == secret
    assert Vault(session.folder, bytes(32)).read("session") is None, "another key"
    (session.folder / "session").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert vault.read("session") is None, "changed by someone"
    (session.folder / "other").write_bytes(raw)
    assert vault.read("other") is None, "one file passed off as another"
    folder = session.folder
    other = Session(tmp_path)  # a second window must not delete the first one's
    assert folder.exists()
    session.end()
    other.end()
    assert not folder.exists() and not list(tmp_path.iterdir())


def test_leftovers_of_a_power_cut_are_removed(tmp_path):
    from privcensored.recovery import Session

    old = tmp_path / "abc"
    old.mkdir()
    (old / "lock").touch()
    (old / "session").write_bytes(b"x")
    session = Session(tmp_path)
    assert not old.exists()
    session.end()


def test_nothing_hides_in_transparent_areas(tmp_path):
    """The colours under a fully transparent area must not reach the export."""
    pixels = np.full((40, 40, 4), 200, np.uint8)
    pixels[:20, :, :3] = np.arange(20 * 40 * 3).reshape(20, 40, 3) % 255
    pixels[:10, :, 3], pixels[10:20, :, 3] = 0, 3
    Image.fromarray(pixels).save(tmp_path / "a.png")
    colours, alpha = load_image(tmp_path / "a.png")
    for name in ("b.png", "b.jpg"):
        export_photo(tmp_path / name, colours, alpha, [], [Layer()])
        result = np.asarray(Image.open(tmp_path / name).convert("RGBA"))
        assert np.ptp(result[:18, :, :3]) <= 2, name
    assert (np.asarray(Image.open(tmp_path / "b.png"))[..., 3] == pixels[..., 3]).all()


# --- Found by the black-box test of 0.13 --------------------------------------


@pytest.fixture
def window(monkeypatch, tmp_path):
    """The real window, with a finder that finds nothing by itself."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from privcensored.ui import main_window

    app = QApplication.instance() or QApplication([])
    # In a file of this test, never in the user's own settings. Windows saves nothing without a name.
    app.setOrganizationName("PrivCensored test")
    app.setApplicationName("PrivCensored test")
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "config"))
    QSettings().clear()  # an earlier test may have changed them
    monkeypatch.setattr(main_window.PhotoFinder, "ask", lambda self, tasks: None)
    window = main_window.MainWindow()
    window.app = app
    yield window
    window.close()


def open_photo(window, folder, name, faces, layers):
    path = folder / name
    Image.new("RGB", (320, 240), (90, 120, 150)).save(path)
    window.add_files([path])
    window.files.setCurrentRow(len(window.media) - 1)
    window.loader.wait(10)
    picture = window.loader.load(path)
    window._on_photo_loaded(path, picture, "")
    window.file.layers[:] = layers
    window.panel.show_look(window.file.layers)
    window.file.faces, window.file.done = faces, frozenset({"face", "body"})
    window._faces_changed()
    return window.file


def cards(window):
    return {card.person: card.state for card in window.found.cards}


def test_cards_tell_what_the_export_really_covers(window, tmp_path, face):
    parts = [replace(part(kind, x), person=n) for n, (kind, x) in
             enumerate((("breasts", 20), ("genitals", 120), ("male_chest", 220)), 1)]
    file = open_photo(window, tmp_path, "a.png", parts, [Layer(region="body", effect="cover")])
    assert cards(window) == {1: "covered", 2: "covered", 3: "visible"}
    assert "2 covered, 1 visible" in window.info.text()
    file.layers[0].region = "genitals"
    window._look_changed()
    assert cards(window) == {1: "visible", 2: "covered", 3: "visible"}
    window._toggle_person(3)  # cover it anyway, and take that back
    assert cards(window)[3] == "covered"
    export_photo(tmp_path / "out.png", window.frame, None, file.faces, file.layers)
    pixels = np.asarray(Image.open(tmp_path / "out.png"))
    assert pixels[80, 240].max() == 0 and pixels[80, 140].max() == 0 and pixels[80, 40].max() > 0
    window._undo()
    assert cards(window)[3] == "visible"
    window._cover_everyone(True, [1, 2, 3])
    assert set(cards(window).values()) == {"covered"}
    window._cover_everyone(False, [1, 3])
    assert cards(window) == {1: "visible", 2: "covered", 3: "visible"}
    file.layers[0].opacity = 0
    window._look_changed()
    assert set(cards(window).values()) == {"visible"}


def test_forced_covers_in_videos_survive_undo_and_a_new_search():
    chest = lambda i: [replace(walking(i), kind="male_chest", manual=False)]
    analysis = track(chest)
    look = [Layer(region="body", effect="cover")]
    assert not is_covered(analysis.faces_at(0.4)[0], look)
    state = analysis.state()
    analysis.forced = frozenset({1})
    assert is_covered(analysis.faces_at(0.4)[0], look)
    again = track(chest)
    again.adopt(analysis)
    assert again.forced == {1}
    analysis.restore(state)
    assert not is_covered(analysis.faces_at(0.4)[0], look)


def test_what_is_not_covered_is_not_counted(tmp_path, face):
    make_video(tmp_path / "a.mp4", frames=4, audio=None)
    for layers, covered in (([Layer(effect="cover")], 4), ([Layer(effect="cover", opacity=0)], 0),
                            ([Layer(region="body", effect="cover")], 0), ([], 0)):
        assert export_video(tmp_path / "a.mp4", tmp_path / "b.mp4", layers, always(face)) == (4, covered)


def test_changing_the_sensitivity_and_leaving_searches_again(window, tmp_path, face):
    first = open_photo(window, tmp_path, "a.png", [replace(face, manual=False, person=1)], [Layer(effect="cover")])
    open_photo(window, tmp_path, "b.png", [], [Layer(effect="cover")])
    window.files.setCurrentRow(0)
    window.sensitivity.setValue(70)
    window.files.setCurrentRow(1)
    assert first.sensitivity == 70 and first.missing == ("face",) and not first.faces


def test_space_and_arrows_work_on_what_has_the_focus(window, tmp_path, face):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    file = open_photo(window, tmp_path, "a.png", [replace(face, manual=False, person=1)], [Layer(effect="cover")])
    window.show()
    window.activateWindow()
    window.found.uncover.setFocus()
    QTest.keyClick(window.found.uncover, Qt.Key.Key_Space)
    assert not file.faces[0].enabled
    window.panel.open("search")
    slider = window.sensitivity.slider
    before = slider.value()
    slider.setFocus()
    QTest.keyClick(slider, Qt.Key.Key_Right)
    assert slider.value() == before + 1
    QTest.keyClick(slider, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert slider.value() == before + 11


def test_a_missing_own_image_never_shows_the_face(window, tmp_path, face):
    Image.new("RGB", (30, 30), "white").save(tmp_path / "own.png")
    look = Layer(effect="image", image_path=str(tmp_path / "own.png"))
    (tmp_path / "own.png").unlink()
    open_photo(window, tmp_path, "a.png", [replace(face, manual=False, person=1)], [look])
    assert "moved or deleted" in window.info.text()
    middle = window.preview.image.pixelColor(150, 110)
    assert middle.lightness() < 20


def test_grey_photos_with_16_bits_are_not_white(tmp_path):
    grey = np.tile(np.linspace(0, 65535, 100).astype(np.uint16), (50, 1))
    Image.fromarray(grey).save(tmp_path / "a.png")
    pixels, _ = load_image(tmp_path / "a.png")
    assert abs(int(pixels[10, 50, 0]) - 128) < 3 and pixels[10, 0, 0] == 0


def test_a_very_thin_picture_can_be_searched():
    thin = np.full((4, 9000, 3), 120, np.uint8)
    assert shrink(thin, [], 1600)[0].shape[0] == 1
    assert FaceDetector(0.6).detect_photo(thin) == []


def seconds(path, kind="video"):
    with av.open(str(path)) as file:
        stream = file.streams.get({kind: 0})[0]
        return float(stream.duration * stream.time_base)


def test_a_still_ending_keeps_its_length(tmp_path, face):
    source = tmp_path / "a.mkv"
    with av.open(str(source), "w") as out:
        v = out.add_stream("libx264", rate=25)
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 64, 64, "yuv420p"
        v.codec_context.time_base = Fraction(1, 25)
        for pts in (*range(20), 100):  # one picture stays on screen for three seconds
            picture = av.VideoFrame.from_ndarray(np.full((64, 64, 3), pts * 2, np.uint8), format="bgr24")
            picture.pts, picture.time_base = pts, Fraction(1, 25)
            out.mux(v.encode(picture))
        out.mux(v.encode(None))
    export_video(source, tmp_path / "b.mp4", [], lambda _time: [])
    assert abs(seconds(tmp_path / "b.mp4") - 101 / 25) < 0.05
    make_video(tmp_path / "c.mp4", frames=30)
    export_video(tmp_path / "c.mp4", tmp_path / "d.mp4", [], lambda _time: [])
    assert abs(seconds(tmp_path / "d.mp4") - 30 / 25) < 0.01


@pytest.mark.parametrize("sound", ("libmp3lame", "ac3"))
def test_avi_sound_with_rounded_times(tmp_path, sound):
    make_video(tmp_path / "a.avi", frames=50, audio=sound)
    export_video(tmp_path / "a.avi", tmp_path / "b.mp4", [], lambda _time: [])
    assert abs(seconds(tmp_path / "b.mp4", "audio") - 2) < 0.1


def test_a_recording_without_a_length_is_measured(tmp_path):
    with open(tmp_path / "a.webm", "wb") as plain:
        stream = type("Pipe", (), {"write": lambda self, data: plain.write(data)})()
        with av.open(stream, "w", format="webm") as out:
            v = out.add_stream("libvpx", rate=25)
            v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 64, 64, "yuv420p"
            for i in range(50):
                out.mux(v.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), i, np.uint8), format="bgr24")))
            out.mux(v.encode(None))
    reader = VideoReader(tmp_path / "a.webm")
    times = []
    for time, _picture in reader.play_from(0):
        times.append(time)
        assert abs(reader.duration - 2) < 0.1  # asking must not disturb the reading
    reader.close()
    assert len(times) == 50


def test_long_and_odd_names(tmp_path):
    for name in ("n" * 240, "\u9854" * 80):
        target = output_path(tmp_path / f"{name}.jpg", tmp_path, ".png")
        save_image(target, np.zeros((4, 4, 3), np.uint8))
        assert target.exists() and output_path(tmp_path / f"{name}.jpg", tmp_path, ".png") != target
    (tmp_path / "my.clip.png").touch()
    assert free_path(tmp_path, "my.clip", ".png").name == "my.clip_2.png"


def test_the_program_has_its_icon(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from privcensored.ui.app_icon import set_app_icon

    app = QApplication.instance() or QApplication([])
    set_app_icon(app)
    sizes = {size.width() for size in app.windowIcon().availableSizes()}
    assert {16, 32, 48, 256} <= sizes
