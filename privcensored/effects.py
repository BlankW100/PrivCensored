"""Censor effects.

Every effect works the same way: cut an upright, rotated-to-match patch out of
the frame, build a replacement picture and an opacity mask for it, then place
it back at the face's angle. Sizes are relative to the face, so one setting
gives the same amount of censoring on near and distant faces.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .body import CHESTS, PARTS, pair_chests
from .detector import Face, Nudge

FACE_REGIONS = {"face": "Full face", "eyes": "Eyes", "mouth": "Mouth", "both": "Eyes and mouth"}
# Exposed 18+ parts only. "body" means all of them except a bare male chest.
BODY_REGIONS = {"body": "18+ body parts", **PARTS}
REGIONS = {**FACE_REGIONS, **BODY_REGIONS}
EFFECTS = {
    "mosaic": "Mosaic",
    "cover": "Bar / solid cover",
    "glitch": "Glitch",
    "emoji": "Emoji",
    "image": "Own image",
    "blur": "Blur",
}
EMOJI_DIR = Path(__file__).parent / "emoji"
RANDOM_EMOJI = "random"

FONTS = {
    "Arial Bold": ["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"],
    "Impact": ["impact.ttf"],
    "Consolas": ["consolab.ttf", "Menlo.ttc", "DejaVuSansMono-Bold.ttf"],
    "Comic Sans": ["comicbd.ttf", "Comic Sans MS Bold.ttf"],
    "Georgia": ["georgiab.ttf", "Georgia Bold.ttf"],
}
# Used for characters the chosen font does not have. All ship with Windows;
# the second half are the usual Linux and macOS ones. (file, index in file)
_NOTO = "NotoSansCJK-Bold.ttc"
SCRIPT_FONTS = {
    "japanese": [("YuGothB.ttc", 0), ("meiryob.ttc", 0), ("msgothic.ttc", 0), (_NOTO, 0),
                 ("Hiragino Sans GB.ttc", 0)],
    "korean": [("malgunbd.ttf", 0), ("malgun.ttf", 0), (_NOTO, 1), ("AppleSDGothicNeo.ttc", 0)],
    "chinese": [("msyhbd.ttc", 0), ("msyh.ttc", 0), ("simhei.ttf", 0), (_NOTO, 2), ("PingFang.ttc", 0),
                ("Hiragino Sans GB.ttc", 0), ("STHeiti Medium.ttc", 0)],
    "other": [("segoeuib.ttf", 0), ("arialbd.ttf", 0), ("Arial Bold.ttf", 0), ("DejaVuSans-Bold.ttf", 0)],
}

CHEST_STYLES = {
    "bar": "One box over both",
    "each": "A box on each",
    "nipples": "Nipples only",
}

MAX_PATCH = 1200


@dataclass
class Layer:
    """One censor effect on one part of the face. Layers can be stacked."""

    region: str = "face"
    effect: str = "mosaic"
    opacity: int = 100  # %
    width: int = 100  # % of the default cover size
    height: int = 100
    rotate: int = 0  # degrees, on top of the head tilt
    offset_x: int = 0  # % of face width
    offset_y: int = 0
    chest: str = "bar"  # see CHEST_STYLES
    corner: int = 0  # 0 = square corners, 100 = oval
    # Mosaic
    blocks: int = 8  # blocks across the face
    block_shape: str = "square"  # square, hexagon, dots
    # Bar / cover
    color: str = "#000000"
    text: str = ""
    text_color: str = "#ffffff"
    font: str = "Arial Bold"
    text_size: int = 60  # % of the bar height
    # Glitch
    glitch_mode: str = "safe"  # safe replaces the pixels, real distorts them
    strength: int = 60
    slice_size: int = 20
    color_split: int = 40
    speed: int = 12  # changes per second
    moving: int = 1  # 0 = frozen
    # Emoji / image
    emoji: str = "1f600"
    image_path: str = ""
    # Blur
    blur: int = 70
    # A look for this person only. It replaces the general look for them.
    person: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Layer":
        known = {f.name: f.type for f in fields(cls)}
        clean = {}
        for key, value in data.items():
            kind = {"int": int, "str": str}.get(known.get(key))
            if kind and isinstance(value, kind) and not isinstance(value, bool):
                clean[key] = value
        person = data.get("person")
        if person is not None:
            # Dropping a bad number would turn this into a look for everyone.
            if not isinstance(person, int) or isinstance(person, bool) or person < 0:
                raise ValueError("Unknown person in preset")
            clean["person"] = person
        layer = cls(**clean)
        if layer.region not in REGIONS or layer.effect not in EFFECTS or layer.chest not in CHEST_STYLES:
            raise ValueError("Unknown region or effect in preset")
        return layer


@dataclass
class Area:
    """A rotated rectangle in frame coordinates."""

    cx: float
    cy: float
    w: float
    h: float
    angle: float  # radians
    tilt: float = 0.0  # tilt of the head itself, the direction nudges move in
    unit: float = 1.0  # face width, the unit nudges are counted in


# --- Geometry ---------------------------------------------------------------


def points_reliable(face: Face) -> bool:
    """Can the eye and mouth points be trusted for placing a small bar?"""
    if face.unsure:
        return False
    # Compare in the direction the face was found in.
    cos, sin = np.cos(face.turn), np.sin(face.turn)
    pts = (face.points - face.centre) @ np.array([[cos, -sin], [sin, cos]])
    inside = (np.abs(pts) < [face.box_w * 0.7, face.box_h * 0.7]).all()
    eye_gap = np.hypot(*(face.points[1] - face.points[0]))
    return bool(inside and eye_gap > 0.15 * min(face.box_w, face.box_h))


def _line_angle(a, b) -> float:
    return float(np.arctan2(b[1] - a[1], b[0] - a[0]))


def _difference(a: float, b: float) -> float:
    return float((a - b + np.pi) % (2 * np.pi) - np.pi)


def face_angle(face: Face) -> float:
    return _line_angle(face.points[0], face.points[1]) if points_reliable(face) else face.turn


def _made_for(layer: Layer, face: Face) -> bool:
    """Is this layer meant for this kind of thing, whoever it is?"""
    if face.kind == "face":
        return layer.region in FACE_REGIONS
    if layer.region not in BODY_REGIONS:
        return False
    # What the user drew or covered by hand counts, whatever kind the look is for.
    return face.manual or face.forced or layer.region == face.kind or (
        layer.region == "body" and face.kind != "male_chest"
    )


def layer_covers(layer: Layer, face: Face, layers: list[Layer] | None = None) -> bool:
    """Does this layer apply to this face or body part?

    Give the whole look as `layers` too. Without it nobody can tell whether the
    person has a look of their own, which replaces the general one.
    """
    if not _made_for(layer, face):
        return False
    if layer.person is not None:
        return layer.person == face.person
    return not any(own.person is not None and own.person == face.person and _made_for(own, face)
                   for own in layers or ())


def layers_for(layers: list[Layer], face: Face) -> list[Layer]:
    """The layers that really cover this face: their own, or else the general ones."""
    return [layer for layer in layers if layer_covers(layer, face, layers)]


def person_layer(layers: list[Layer], face: Face) -> Layer | None:
    """The layer that applies to this face. The first one, if they are stacked."""
    return next(iter(layers_for(layers, face)), None)


def is_covered(face: Face, layers: list[Layer]) -> bool:
    """Is this really hidden by this look? Used for all counts and warnings."""
    return face.enabled and any(layer.opacity > 0 for layer in layers_for(layers, face))


def general_layers(layers: list[Layer]) -> list[Layer]:
    """The look without the parts for single people, for other files and presets."""
    return [layer for layer in layers if layer.person is None]


def drop_looks(layers: list[Layer], person: int) -> list[Layer]:
    """After a person was removed."""
    return [layer for layer in layers if layer.person != person]


def join_looks(layers: list[Layer], a: int, b: int) -> list[Layer]:
    """After `Analysis.join_people(a, b)`. The lower number keeps its own look,
    or gets the other one's if it had none."""
    keep, gone = min(a, b), max(a, b)
    if any(layer.person == keep for layer in layers):
        return drop_looks(layers, gone)
    return [replace(layer, person=keep) if layer.person == gone else layer for layer in layers]


def renumber_looks(layers: list[Layer], numbers: dict[int, int], kind: str) -> list[Layer]:
    """After a new search for "face" or "body", see `Analysis.renumbered`.
    Looks of people who were not found again are dropped, so nobody else gets them."""
    regions = FACE_REGIONS if kind == "face" else BODY_REGIONS
    result = []
    for layer in layers:
        if layer.person is None or layer.region not in regions:
            result.append(layer)
        elif layer.person in numbers:
            result.append(replace(layer, person=numbers[layer.person]))
    return result


def wants_faces(layers: list[Layer]) -> bool:
    return any(layer.region in FACE_REGIONS for layer in layers)


def wants_body(layers: list[Layer]) -> bool:
    return any(layer.region in BODY_REGIONS for layer in layers)


def split_layers(layers: list[Layer]) -> list[Layer]:
    """Eyes and mouth are drawn and adjusted like two covers with one look."""
    return [
        part for layer in layers
        for part in ([replace(layer, region=r) for r in ("eyes", "mouth")] if layer.region == "both" else [layer])
    ]


def layer_areas(
    faces: list[Face], layer: Layer, layers: list[Layer] | None = None
) -> list[tuple[Face, list[Area]]]:
    """Where a layer draws, for every face or part it covers. `layers` is the
    whole look, see `layer_covers`."""
    covered = [face for face in faces if face.enabled and layer_covers(layer, face, layers)]
    mates: dict[int, Face | None] = {}
    if layer.chest != "each":
        for left, right in pair_chests([f for f in faces if _made_for(layer, f)]):
            mates[id(left)] = right
            if right:
                mates[id(right)] = left
    result = []
    for face in covered:
        mate = mates.get(id(face))
        both = mate is not None and mate.enabled and layer_covers(layer, mate, layers)
        if layer.chest == "bar" and both and face.person > mate.person:
            continue  # the other side draws the box over both
        alone = face.kind in CHESTS and mate is None
        result.append((face, region_areas(face, layer, mate if both or layer.chest == "nipples" else None, alone)))
    return result


def _chest_spot(face: Face, layer: Layer, mate: Face | None, alone: bool):
    """Middle, size and tilt of a chest cover."""
    (cx, cy), w, h = face.centre, face.box_w, face.box_h
    if layer.chest == "nipples":
        # The model gives the whole breast. The nipple is near its middle, and a
        # little further out, so this stays about half the size of the breast.
        if mate:
            out = np.array(face.centre) - mate.centre
            cx, cy = np.array(face.centre) + out / max(1.0, np.hypot(*out)) * w * 0.1
        return (float(cx), float(cy + h * 0.05)), w * 0.6, h * 0.5, 0.0
    if layer.chest == "bar" and mate:
        left, right = sorted((face, mate), key=lambda f: f.centre[0])
        dx, dy = np.array(right.centre) - left.centre
        middle = (np.array(left.centre) + right.centre) / 2
        wide = np.hypot(dx, dy) + (left.box_w + right.box_w) / 2 * 1.35
        return tuple(middle), wide, max(left.box_h, right.box_h) * 1.35, float(np.arctan2(dy, dx))
    if layer.chest == "bar" and alone:
        # The other side was not found. Reach far enough both ways to cover it.
        return (cx, cy), w * 3.1, h * 1.4, 0.0
    return (cx, cy), w * 1.4, h * 1.4, 0.0


def region_areas(face: Face, layer: Layer, mate: Face | None = None, alone: bool = False) -> list[Area]:
    if layer.region == "both":
        return [area for part in split_layers([layer]) for area in region_areas(face, part)]
    angle = face_angle(face)
    # The box is aligned with `turn`. Work out its size along the head's tilt.
    rest = _difference(angle, face.turn)
    c2, s2 = np.cos(rest) ** 2, np.sin(rest) ** 2
    fw = face.box_w * c2 + face.box_h * s2
    fh = face.box_h * c2 + face.box_w * s2
    pts = face.points
    region = layer.region if points_reliable(face) else "face"  # fail safe

    if face.kind in CHESTS:
        middle, wide, tall, angle = _chest_spot(face, layer, mate, alone)
        spots = [(middle, wide, tall)]
    elif face.kind != "face":
        # Generous, because these boxes are less exact than faces.
        spots = [(face.centre, fw * 1.4, fh * 1.4)]
    elif region == "face":
        # 30-35% bigger than the detected box, to take in chin and hairline.
        spots = [(face.centre, fw * 1.30, fh * 1.35)]
    else:
        # Sizes follow the face box, which is steadier than the eye points and
        # still works when a turned head brings the eyes closer together.
        eye_gap = float(np.hypot(*(pts[1] - pts[0])))
        picture = layer.effect in ("emoji", "image")
        tall = max(fw * 0.35, fh * 0.26)
        if region == "eyes":
            if picture:
                side = max(eye_gap * 0.95, fw * 0.35)
                spots = [(tuple(pts[0]), side, side), (tuple(pts[1]), side, side)]
            else:
                spots = [(tuple((pts[0] + pts[1]) / 2), max(fw * 1.43, eye_gap * 2.6), tall)]
        else:
            mouth = _line_angle(pts[3], pts[4])
            if abs(_difference(mouth, angle)) < np.radians(35):
                angle = mouth  # follow the mouth itself
            size = (fw * 0.40, fw * 0.40) if picture else (fw * 1.2, tall)
            spots = [(tuple((pts[3] + pts[4]) / 2), *size)]

    cos, sin = np.cos(angle), np.sin(angle)
    ox, oy = layer.offset_x / 100 * fw, layer.offset_y / 100 * fw
    turn = angle + np.radians(layer.rotate)
    nudge = face.adjust.get(layer.region, Nudge())
    ox, oy = ox + nudge.dx * fw, oy + nudge.dy * fw
    turn += nudge.turn
    return [
        Area(
            float(cx + ox * cos - oy * sin),
            float(cy + ox * sin + oy * cos),
            max(2.0, float(w) * layer.width / 100 * nudge.sx),
            max(2.0, float(h) * layer.height / 100 * nudge.sy),
            float(turn),
            float(angle),
            float(fw),
        )
        for (cx, cy), w, h in spots
    ]


# --- Building blocks --------------------------------------------------------


def _bgr(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[4:6], 16), int(value[2:4], 16), int(value[0:2], 16)


@lru_cache(maxsize=64)
def _shape_mask(w: int, h: int, corner: int) -> np.ndarray:
    """Rectangle whose corners round off until it becomes an oval."""
    if corner <= 0:
        return np.ones((h, w), np.float32)
    rx, ry = max(corner / 100 * w / 2, 1e-3), max(corner / 100 * h / 2, 1e-3)
    xs = np.abs(np.arange(w) + 0.5 - w / 2) - (w / 2 - rx)
    ys = np.abs(np.arange(h) + 0.5 - h / 2) - (h / 2 - ry)
    dist = np.hypot(np.maximum(xs, 0)[None] / rx, np.maximum(ys, 0)[:, None] / ry)
    return np.clip((1 - dist) * min(rx, ry) + 0.5, 0, 1).astype(np.float32)


@lru_cache(maxsize=256)
def _font(name: str, size: int):
    """`name` is a font from the list, or a script such as "korean"."""
    choices = SCRIPT_FONTS.get(name) or [(file, 0) for file in FONTS.get(name, [])]
    for file, index in choices + SCRIPT_FONTS["other"]:
        try:
            return ImageFont.truetype(file, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _script(char: str) -> str:
    code = ord(char)
    if 0x3040 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF or 0xFF66 <= code <= 0xFF9F:
        return "japanese"
    if 0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
        return "korean"
    if 0x2E80 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF or 0xFE30 <= code <= 0xFE4F or (
        0xFF00 <= code <= 0xFFEF or 0x20000 <= code <= 0x3FFFF
    ):
        return "han"
    return "latin"


def text_runs(text: str, font: str) -> list[tuple[str, str]]:
    """Split text into (piece, font name), so mixed languages all show."""
    scripts = [_script(c) for c in text]
    # Chinese characters are drawn in the style of the language around them.
    han = next((s for s in ("japanese", "korean") if s in scripts), "chinese")
    runs: list[tuple[str, str]] = []
    for char, script in zip(text, scripts):
        name = {"latin": font, "han": han}.get(script, script)
        if runs and (runs[-1][1] == name or char == " "):
            runs[-1] = (runs[-1][0] + char, runs[-1][1])
        else:
            runs.append((char, name))
    return runs


@lru_cache(maxsize=64)
def _text_mask(text: str, font: str, size_pct: int, w: int, h: int) -> np.ndarray:
    """Text drawn as large as the bar allows, centred."""
    runs = text_runs(text, font)

    def measure(size):
        """Width, and how far the text reaches above and below the baseline."""
        fonts = [_font(name, size) for _, name in runs]
        boxes = [f.getbbox(piece, anchor="ls") for f, (piece, _) in zip(fonts, runs)]
        width = sum(f.getlength(piece) for f, (piece, _) in zip(fonts, runs))
        return fonts, width, min(b[1] for b in boxes), max(b[3] for b in boxes)

    size = max(4, round(h * size_pct / 100))
    _, width, top, bottom = measure(size)
    room = min(w * 0.92 / max(1, width), h * 0.92 / max(1, bottom - top), 1)
    fonts, width, top, bottom = measure(max(4, int(size * room)))
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    x, baseline = (w - width) / 2, h / 2 - (top + bottom) / 2
    for used, (piece, _) in zip(fonts, runs):
        draw.text((x, baseline), piece, font=used, fill=255, anchor="ls")
        x += used.getlength(piece)
    return np.asarray(canvas, np.float32) / 255


@lru_cache(maxsize=32)
def _load_picture(path: str, _modified: float) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        side = min(im.size)  # always 1:1, cut from the middle
        im = ImageOps.fit(im, (min(side, MAX_PATCH),) * 2)
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGBA2BGRA)


def load_picture(path: str | Path) -> np.ndarray:
    path = Path(path)
    return _load_picture(str(path), path.stat().st_mtime)


def emoji_names() -> list[str]:
    return sorted(p.stem for p in EMOJI_DIR.glob("*.png"))


def _picture_for(layer: Layer, index: int) -> np.ndarray:
    if layer.effect == "image":
        if not layer.image_path:
            raise ValueError("Upload an image for the 'Own image' layer first.")
        return load_picture(layer.image_path)
    name = layer.emoji
    if name == RANDOM_EMOJI:
        names = emoji_names()
        name = names[(index * 7 + 3) % len(names)]
    return load_picture(EMOJI_DIR / f"{name}.png")


# --- Effects. Each returns (picture, mask) for an upright patch --------------


def _mosaic(src: np.ndarray, layer: Layer, face_w: float):
    h, w = src.shape[:2]
    cell = max(1.0, face_w / max(1, layer.blocks))
    nx, ny = max(1, round(w / cell)), max(1, round(h / cell))
    if layer.block_shape == "hexagon":
        return _hexagons(src, cell), None
    small = cv2.resize(src, (nx, ny), interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if layer.block_shape == "dots":
        xs = ((np.arange(w) + 0.5) * nx / w) % 1 - 0.5
        ys = ((np.arange(h) + 0.5) * ny / h) % 1 - 0.5
        dots = np.hypot(xs[None], ys[:, None]) < 0.46
        backdrop = (src.mean(axis=(0, 1)) * 0.35).astype(np.uint8)
        big = np.where(dots[..., None], big, backdrop)
    return big, None


def _hexagons(src: np.ndarray, cell: float) -> np.ndarray:
    h, w = src.shape[:2]
    row = cell * np.sqrt(3) / 2
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    best = np.full((h, w), np.inf, np.float32)
    ids = np.zeros((h, w), np.int32)
    columns = int(w / cell) + 4
    base = np.floor(ys / row).astype(np.int32)
    for step in (0, 1):  # the nearest centre is in the row above or below
        r = base + step
        shift = (r % 2) * cell / 2
        c = np.round((xs - shift) / cell).astype(np.int32)
        dist = (xs - c * cell - shift) ** 2 + (ys - r * row) ** 2
        closer = dist < best
        best[closer] = dist[closer]
        ids[closer] = (r * columns + c + 1)[closer]
    flat = ids.ravel()
    count = np.maximum(np.bincount(flat), 1)
    means = [np.bincount(flat, src[..., k].ravel()) / count for k in range(3)]
    return np.stack(means, -1)[ids].astype(np.uint8)


def _cover(src: np.ndarray, layer: Layer):
    h, w = src.shape[:2]
    out = np.full((h, w, 3), _bgr(layer.color), np.float32)
    if layer.text.strip():
        ink = _text_mask(layer.text.strip(), layer.font, layer.text_size, w, h)[..., None]
        out = out * (1 - ink) + np.array(_bgr(layer.text_color), np.float32) * ink
    return out.astype(np.uint8), None


def _safe_glitch(src: np.ndarray, layer: Layer, rng: np.random.Generator, face_w: float):
    """Static, colour bars and scan lines. Uses none of the original pixels."""
    h, w = src.shape[:2]
    cell = max(2, round(face_w * 0.02))
    noise = rng.integers(10, 170, (h // cell + 1, w // cell + 1, 1), np.uint8)
    out = np.repeat(noise, 3, 2).repeat(cell, 0).repeat(cell, 1)[:h, :w].copy()
    palette = np.array(
        [[255, 255, 0], [255, 0, 255], [0, 255, 255], [40, 40, 255], [255, 80, 30],
         [90, 255, 60], [240, 240, 240], [10, 10, 10]], np.uint8,
    )
    band = max(2, round(face_w * layer.slice_size / 200))
    y = 0
    while y < h:
        tall = int(rng.integers(max(1, band // 3), band + 2))
        if rng.random() < layer.strength / 100:
            x = int(rng.integers(-w // 3, w))
            long = int(rng.integers(max(2, w // 8), w + 1))
            color = palette[rng.integers(len(palette))]
            x0, x1 = max(0, x), max(0, x + long)
            strip = out[y : y + tall, x0:x1]
            strip[:] = (strip * 0.25 + color * 0.75).astype(np.uint8)
        y += tall
    split = round(face_w * layer.color_split / 1000)
    if split:
        out[..., 2] = np.roll(out[..., 2], split, 1)
        out[..., 0] = np.roll(out[..., 0], -split, 1)
    line = max(2, cell)
    out[(np.arange(h) // line) % 2 == 1] //= 2
    return out, None


def _real_glitch(src: np.ndarray, layer: Layer, rng: np.random.Generator, face_w: float):
    """Slices and shifts the actual face. Stylish, but parts stay visible."""
    h, w = src.shape[:2]
    out = src.copy()
    band = max(2, round(face_w * layer.slice_size / 200))
    y = 0
    while y < h:
        tall = int(rng.integers(max(1, band // 3), band + 2))
        if rng.random() < 0.75:
            reach = max(1, int(w * layer.strength / 200))
            out[y : y + tall] = np.roll(out[y : y + tall], int(rng.integers(-reach, reach + 1)), 1)
        y += tall
    split = round(face_w * layer.color_split / 400)
    out[..., 2] = np.roll(out[..., 2], split, 1)
    out[..., 0] = np.roll(out[..., 0], -split, 1)
    line = max(2, round(face_w * 0.015))
    dark = (np.arange(h) // line) % 2 == 1
    out[dark] = (out[dark] * 0.75).astype(np.uint8)
    return out, None


def _blur(src: np.ndarray, layer: Layer, face_w: float):
    h, w = src.shape[:2]
    sigma = max(0.5, face_w * 0.30 * layer.blur / 100)
    shrink = max(1.0, sigma / 4)
    small = cv2.resize(
        src, (max(1, round(w / shrink)), max(1, round(h / shrink))), interpolation=cv2.INTER_AREA
    )
    small = cv2.GaussianBlur(small, (0, 0), sigma / shrink, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), None


def _fit_picture(area: Area, picture: np.ndarray, region: str) -> Area:
    """Keep the picture's proportions while covering the area."""
    ph, pw = picture.shape[:2]
    scale = area.w / pw if region in ("eyes", "mouth") else max(area.w / pw, area.h / ph)
    return Area(area.cx, area.cy, pw * scale, ph * scale, area.angle, area.tilt, area.unit)


# --- Compositing ------------------------------------------------------------


def _draw(frame, area: Area, layer: Layer, face_w: float, index: int, time: float):
    picture = None
    if layer.effect in ("emoji", "image"):
        picture = _picture_for(layer, index)
        area = _fit_picture(area, picture, layer.region)

    shrink = min(1.0, MAX_PATCH / max(area.w, area.h))
    pw, ph = max(2, round(area.w * shrink)), max(2, round(area.h * shrink))
    cos, sin = np.cos(area.angle), np.sin(area.angle)
    sx, sy = area.w / pw, area.h / ph
    # Patch pixel -> frame pixel.
    m = np.array([[cos * sx, -sin * sy, 0], [sin * sx, cos * sy, 0]], np.float64)
    m[:, 2] = np.array([area.cx, area.cy]) - m[:, :2] @ [(pw - 1) / 2, (ph - 1) / 2]

    corners = m @ np.array([[0, pw, pw, 0], [0, 0, ph, ph], [1, 1, 1, 1]], np.float64)
    fh, fw = frame.shape[:2]
    x0, y0 = np.floor(corners.min(1)).astype(int) - 2
    x1, y1 = np.ceil(corners.max(1)).astype(int) + 2
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)
    if x0 >= x1 or y0 >= y1:
        return

    if picture is not None:
        resized = cv2.resize(picture, (pw, ph), interpolation=cv2.INTER_AREA)
        content, mask = resized[..., :3], resized[..., 3].astype(np.float32) / 255
    else:
        src = np.zeros((ph, pw, 3), np.uint8)
        if not (layer.effect == "cover" or (layer.effect == "glitch" and layer.glitch_mode == "safe")):
            src = cv2.warpAffine(
                frame, m, (pw, ph), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        patch_face_w = max(2.0, face_w * shrink)
        if layer.effect == "mosaic":
            content, mask = _mosaic(src, layer, patch_face_w)
        elif layer.effect == "cover":
            content, mask = _cover(src, layer)
        elif layer.effect == "blur":
            content, mask = _blur(src, layer, patch_face_w)
        elif layer.effect == "glitch":
            rng = np.random.default_rng([index, int(time * layer.speed) if layer.moving else 0, 77])
            draw = _safe_glitch if layer.glitch_mode == "safe" else _real_glitch
            content, mask = draw(src, layer, rng, patch_face_w)
        else:
            raise ValueError(f"Unknown effect: {layer.effect}")
        mask = _shape_mask(pw, ph, layer.corner)

    to_roi = m.copy()
    to_roi[:, 2] -= [x0, y0]
    size = (int(x1 - x0), int(y1 - y0))
    smooth = cv2.INTER_NEAREST if layer.effect == "mosaic" and area.angle == 0 else cv2.INTER_LINEAR
    placed = cv2.warpAffine(content, to_roi, size, flags=smooth, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(mask, to_roi, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    alpha = (alpha * (layer.opacity / 100))[..., None]
    roi = frame[y0:y1, x0:x1]
    roi[:] = np.rint(roi * (1 - alpha) + placed * alpha).astype(np.uint8)


def apply_layers(
    frame: np.ndarray, faces: list[Face], layers: list[Layer], time: float = 0.0
) -> np.ndarray:
    """Return a censored copy of a BGR frame."""
    out = frame.copy()
    layers = split_layers(layers)
    for layer in layers:
        for index, (face, areas) in enumerate(layer_areas(faces, layer, layers)):
            who = face.person if face.person >= 0 else index
            for area in areas:
                _draw(out, area, layer, min(face.box_w, face.box_h), who, time)
    return out


def is_moving(layers: list[Layer]) -> bool:
    return any(l.effect == "glitch" and l.moving and l.opacity for l in layers)


# --- Privacy label ----------------------------------------------------------

STRONG, MEDIUM, WEAK, NONE = 3, 2, 1, 0
LEVEL_NAMES = {STRONG: "Strong", MEDIUM: "Medium", WEAK: "Weak", NONE: "None"}


def _picture_covers(layer: Layer) -> bool:
    """Does the picture hide a typical face, with no see-through parts?"""
    try:
        if layer.emoji == RANDOM_EMOJI and layer.effect == "emoji":
            pictures = [load_picture(EMOJI_DIR / f"{n}.png") for n in emoji_names()]
        else:
            pictures = [_picture_for(layer, 0)]
    except (OSError, ValueError):
        return False
    face = Face.from_box(50, 40, 100, 130)
    for picture in pictures:
        test = Layer(**{**layer.to_dict(), "opacity": 100})
        area = _fit_picture(region_areas(face, test)[0], picture, "face")
        # Sample the picture's opacity across the face oval.
        turn = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        radius = np.linspace(0, 0.95, 12)[:, None]
        px = 100 + radius * 50 * np.cos(turn) - area.cx
        py = 105 + radius * 65 * np.sin(turn) - area.cy
        cos, sin = np.cos(area.angle), np.sin(area.angle)
        u = (px * cos + py * sin) / area.w + 0.5
        v = (-px * sin + py * cos) / area.h + 0.5
        h, w = picture.shape[:2]
        ok = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        alpha = np.zeros(u.shape)
        alpha[ok] = picture[(v[ok] * h).astype(int), (u[ok] * w).astype(int), 3]
        if (alpha > 240).mean() < 0.97:
            return False
    return True


def layer_privacy(layer: Layer) -> int:
    if layer.region in BODY_REGIONS:
        return NONE  # the label is about recognising the person
    if layer.opacity <= 0:
        return NONE
    if layer.region != "face" or layer.opacity < 100:
        return WEAK
    if layer.effect in ("emoji", "image"):
        return STRONG if _picture_covers(layer) else WEAK
    small = min(layer.width, layer.height) < 80
    moved = max(abs(layer.offset_x), abs(layer.offset_y)) > 15
    if small or moved:
        return WEAK
    if layer.effect == "cover" or (layer.effect == "glitch" and layer.glitch_mode == "safe"):
        return STRONG
    if layer.effect == "mosaic":
        return MEDIUM if layer.blocks <= 10 else WEAK
    if layer.effect == "blur":
        return MEDIUM if layer.blur >= 60 else WEAK
    return WEAK


def privacy_level(layers: list[Layer]) -> int:
    """The strongest layer decides, because layers are stacked. If some people
    have a face look of their own, the weakest covered person decides."""
    own = {layer.person for layer in layers if layer.region in FACE_REGIONS} | {None}
    return min(
        max((layer_privacy(layer) for layer in layers if layer.person == person), default=NONE) for person in own
    )
