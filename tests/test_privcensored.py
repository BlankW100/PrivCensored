"""Tests use drawn shapes and made-up boxes, so no real people are in the repo."""
import zipfile
from fractions import Fraction

import av
import numpy as np
import pytest
from PIL import Image

from privcensored.detector import Face, FaceDetector, HoldFilter, drop_unconfirmed, merge
from privcensored.effects import (
    EFFECTS, MEDIUM, NONE, REGIONS, STRONG, WEAK, Layer, apply_layers, emoji_names, privacy_level,
    region_areas,
)
from privcensored.media import (
    export_photo, export_suffix, export_video, load_image, make_zip, output_path, save_image,
)


class FakeDetector:
    """Always reports the same face, except on the frames listed in `miss`."""

    def __init__(self, face, miss=()):
        self.face, self.miss, self.calls = face, set(miss), 0

    def detect_video(self, _frame):
        self.calls += 1
        return [] if self.calls - 1 in self.miss else [self.face]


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
            picture = np.full((size[1], size[0], 3), 60 + i * 5, np.uint8)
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


@pytest.mark.parametrize("region", REGIONS)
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
    # A dropout in the middle must stay covered.
    counts = export_video(source, target, black, FakeDetector(face, miss=[5, 6]))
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

    class Broken:
        def detect_video(self, *_):
            raise RuntimeError("model crashed")

    with pytest.raises(RuntimeError):
        export_video(source, tmp_path / "out.mp4", [Layer()], Broken())
    assert [p.name for p in tmp_path.iterdir()] == ["in.mp4"]


def test_never_overwrites_the_original(tmp_path, face):
    source = tmp_path / "in.mp4"
    make_video(source)
    with pytest.raises(ValueError):
        export_video(source, source, [Layer()], FakeDetector(face))


def test_mov_and_gif_and_sizes(tmp_path, face):
    source = tmp_path / "in.mp4"
    make_video(source, frames=25, size=(640, 480))
    export_video(source, tmp_path / "a.mov", [Layer(effect="cover")], FakeDetector(face), 360)
    with av.open(str(tmp_path / "a.mov")) as result:
        stream = result.streams.video[0].codec_context
        assert (stream.width, stream.height) == (480, 360) and result.streams.audio
    export_video(source, tmp_path / "small.mp4", [Layer()], FakeDetector(face), 1080)
    with av.open(str(tmp_path / "small.mp4")) as result:
        assert result.streams.video[0].codec_context.height == 480, "never enlarge"
    counts = export_video(source, tmp_path / "a.gif", [Layer(effect="cover")], FakeDetector(face), 360)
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
        assert bar.w > 3 * bar.h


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
