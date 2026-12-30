"""Reading and writing images and videos.

Exports are always new files. Nothing from the original's metadata (location,
device, dates, embedded thumbnails) is carried over.
"""
from __future__ import annotations

import io
import os
import zipfile
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from typing import Callable, Iterator

import av
import cv2
import numpy as np
from av.video.reformatter import Colorspace
from PIL import Image, ImageCms, ImageOps

from .detector import Face
from .effects import Layer, apply_layers, is_covered, is_moving

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
VIDEO_FORMATS = {"MP4": ".mp4", "MOV": ".mov", "GIF (no sound)": ".gif"}
PHOTO_FORMATS = {"PNG": ".png", "JPEG": ".jpeg", "JPG": ".jpg"}
QUALITY = {"1080p": 1080, "720p": 720, "480p": 480, "360p": 360}
CRF = 18  # visually close to the original
GIF_FPS = 15
PHOTO_GIF_SIDE = 1080  # longest side of a moving-glitch photo


class Cancelled(Exception):
    pass


def is_image(path) -> bool:
    return Path(path).suffix.lower() in IMAGE_TYPES


def is_video(path) -> bool:
    return Path(path).suffix.lower() in VIDEO_TYPES


def export_suffix(source: str | Path, layers: list[Layer], video: str, photo: str) -> str:
    """The file type an export will get. A photo with a moving glitch is a GIF."""
    if is_video(source):
        return video
    return ".gif" if is_moving(layers) else photo


def output_path(source: str | Path, folder: str | Path, suffix: str) -> Path:
    """A free file name such as 'clip_censored.mp4'. Never an existing file."""
    return free_path(Path(folder), f"{_short(Path(source).stem, 200)}_censored", suffix)


def free_path(folder: Path, name: str, suffix: str) -> Path:
    """This name, or with a number behind it if there already is such a file."""
    candidate, number = folder / f"{name}{suffix}", 2
    while candidate.exists():
        candidate = folder / f"{name}_{number}{suffix}"
        number += 1
    return candidate


def _short(name: str, size: int) -> str:
    """Systems allow 255 bytes for a file name, and some letters take three."""
    raw = name.encode("utf-8", "ignore")
    return name if len(raw) <= size else raw[:size].decode("utf-8", "ignore")


def make_zip(files: list[Path], target: Path) -> None:
    """Pack finished exports. They are already compressed, so just store them."""
    partial = partial_path(target)
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
            for file in files:
                archive.write(file, file.name)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def partial_path(target: Path) -> Path:
    return target.with_name(f"{_short(target.stem, 220)}.partial{target.suffix}")


# --- Images -----------------------------------------------------------------


INVISIBLE = 16  # of 255: what is more transparent than this cannot be seen


def _eight_bits(im: Image.Image) -> Image.Image:
    """Pillow cuts off 16-bit grey instead of scaling it, which gives plain white."""
    if im.mode != "I" and not im.mode.startswith("I;16"):
        return im
    grey = np.asarray(im)
    return Image.fromarray((grey >> 8 if grey.max() > 255 else grey).astype(np.uint8))


def load_image(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (BGR pixels, transparency or None), turned the right way up."""
    with Image.open(path) as im:
        im = _eight_bits(ImageOps.exif_transpose(im))
        profile = im.info.get("icc_profile")
        alpha = None
        if "A" in im.getbands() or "transparency" in im.info:
            im = im.convert("RGBA")
            alpha = np.asarray(im.getchannel("A")).copy()
        elif im.mode == "CMYK" or profile:
            if profile:
                try:
                    im = ImageCms.profileToProfile(
                        im, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                        ImageCms.createProfile("sRGB"), outputMode="RGB",
                    )
                except (ImageCms.PyCMSError, OSError):
                    pass
        rgb = np.asarray(im.convert("RGB"))
    if alpha is not None:
        # Invisible areas can still hold the colours of a picture, which any
        # photo editor brings back. Nobody sees them here, so nobody would check.
        rgb = np.where(alpha[..., None] < INVISIBLE, np.uint8(255), rgb)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), alpha


def save_image(path: str | Path, pixels: np.ndarray, alpha: np.ndarray | None = None) -> None:
    path = Path(path)
    kind = path.suffix.lower()
    if alpha is not None and kind != ".png":  # JPEG has no transparency
        k = alpha[..., None].astype(np.float32) / 255
        pixels = np.rint(pixels * k + 255 * (1 - k)).astype(np.uint8)
        alpha = None
    im = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
    if alpha is not None:
        im.putalpha(Image.fromarray(alpha))
    options = {} if kind == ".png" else {"quality": 95, "subsampling": 0}
    partial = partial_path(path)
    try:
        im.save(partial, **options)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def shrink(pixels: np.ndarray, faces: list[Face], longest: int) -> tuple[np.ndarray, list[Face]]:
    scale = longest / max(pixels.shape[:2])
    if scale >= 1:
        return pixels, faces
    size = tuple(max(1, round(side * scale)) for side in pixels.shape[1::-1])
    return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA), [f.scaled(scale) for f in faces]


def save_photo_gif(path: str | Path, pixels: np.ndarray, faces: list[Face], layers: list[Layer]) -> None:
    """A two-second loop of a photo with a moving glitch."""
    path = Path(path)
    pixels, faces = shrink(pixels, faces, PHOTO_GIF_SIDE)
    fps = min(GIF_FPS, max(l.speed for l in layers if l.effect == "glitch" and l.moving))
    partial = partial_path(path)
    try:
        with av.open(str(partial), "w", format="gif") as out:
            sink = _GifSink(out, pixels.shape[1], pixels.shape[0], one_palette=True)
            for i in range(max(2, fps * 2)):
                # Half a step in, so rounding never repeats or skips a pattern.
                sink.write(apply_layers(pixels, faces, layers, (i + 0.5) / fps), i / fps)
            sink.close()
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


# --- Videos -----------------------------------------------------------------


def _upright(frame: av.VideoFrame) -> np.ndarray:
    """Decode to BGR and apply the rotation phones store as metadata."""
    pixels = frame.to_ndarray(format="bgr24")
    turns = round((getattr(frame, "rotation", 0) or 0) / 90) % 4
    # The decoder may pad each row; the preview and OpenCV need plain arrays.
    return np.ascontiguousarray(np.rot90(pixels, turns) if turns else pixels)


class Picture:
    """A decoded video frame, turned into pixels only when asked."""

    def __init__(self, frame: av.VideoFrame):
        self._frame = frame

    def __call__(self) -> np.ndarray:
        return _upright(self._frame)

    def tiny(self) -> np.ndarray:
        """32 x 18 grey pixels, enough to notice a new scene. Very cheap."""
        small = self._frame.reformat(width=32, height=18, format="gray", interpolation="AREA")
        return np.ascontiguousarray(small.to_ndarray())


def _length(container, stream) -> float:
    """Seconds of video according to the file, or 0 if it does not say."""
    if stream.duration:
        return float(stream.duration * stream.time_base)
    if not container.duration:
        return 0.0
    if stream.start_time and stream.start_time * stream.time_base > 0.1:
        return 0.0  # some programs count from the start of the clock, others from the first picture
    return container.duration / av.time_base


def _measured_length(path: str | Path) -> float:
    """Streamed recordings do not store their length. Reading through is quick,
    because no picture has to be decoded. Opened apart, because another reader
    of the same container would lose its place."""
    first = last = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for packet in container.demux(stream):
            if packet.pts is not None:
                first = packet.pts if first is None else min(first, packet.pts)
                last = max(last or 0, packet.pts + (packet.duration or 0))
        return float((last - first) * stream.time_base) if last else 0.0


class VideoReader:
    """Random access and playback for the preview."""

    def __init__(self, path: str | Path):
        self.path = path
        self.container = av.open(str(path))
        if not self.container.streams.video:
            self.container.close()
            raise ValueError("This file has no video in it.")
        self.stream = self.container.streams.video[0]
        self.stream.codec_context.thread_type = "AUTO"
        self.start = float((self.stream.start_time or 0) * self.stream.time_base)
        self.position = 0.0  # time of the last frame from frame_at

    @cached_property
    def duration(self) -> float:
        return _length(self.container, self.stream) or _measured_length(self.path)

    def frame_at(self, seconds: float) -> np.ndarray:
        target = self.start + max(0.0, seconds)
        self.container.seek(int(target / self.stream.time_base), stream=self.stream)
        last = None
        for frame in self.container.decode(self.stream):
            last = frame
            if frame.time is None or frame.time >= target - 1e-3:
                break
        if last is None:
            raise ValueError("No picture could be read from this video.")
        if last.time is not None:
            self.position = max(0.0, last.time - self.start)
        return _upright(last)

    def play_from(self, seconds: float) -> Iterator[tuple[float, Picture]]:
        """Yield (time, picture) for each frame. Call the picture to get pixels."""
        target = self.start + max(0.0, seconds)
        self.container.seek(int(target / self.stream.time_base), stream=self.stream)
        for frame in self.container.decode(self.stream):
            time = frame.time if frame.time is not None else target
            if time >= target - 1e-3:
                yield max(0.0, time - self.start), Picture(frame)

    def close(self) -> None:
        self.container.close()


def _resize_to(pixels: np.ndarray, quality: int) -> np.ndarray:
    """Shrink so the short side matches, e.g. 720 for 720p. Never enlarge."""
    h, w = pixels.shape[:2]
    scale = min(1.0, quality / min(h, w))
    # Video needs even sizes.
    size = (max(2, round(w * scale / 2) * 2), max(2, round(h * scale / 2) * 2))
    return pixels if size == (w, h) else cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)


class _GifSink:
    """Turns frames into a GIF, choosing the 256 colours that fit best."""

    def __init__(self, out, width: int, height: int, one_palette: bool = False):
        self.out = out
        self.stream = out.add_stream("gif", rate=GIF_FPS)
        cc = self.stream.codec_context
        cc.width, cc.height, cc.pix_fmt, cc.time_base = width, height, "pal8", Fraction(1, 100)
        # One palette keeps still areas steady but holds every frame in memory,
        # so long videos get a palette per frame instead.
        mode, new = ("full", 0) if one_palette else ("single", 1)
        g = self.graph = av.filter.Graph()
        source = g.add_buffer(width=width, height=height, format="bgr24", time_base=Fraction(1, 100))
        split = g.add("split")
        palette = g.add("palettegen", f"stats_mode={mode}:reserve_transparent=0")
        use = g.add("paletteuse", f"dither=bayer:bayer_scale=4:new={new}")
        sink = g.add("buffersink")
        source.link_to(split)
        split.link_to(palette, 0, 0)
        split.link_to(use, 1, 0)
        palette.link_to(use, 0, 1)
        use.link_to(sink)
        g.configure()

    def write(self, pixels: np.ndarray, time: float) -> None:
        frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
        frame.pts, frame.time_base = round(time * 100), Fraction(1, 100)
        self.graph.push(frame)
        self._drain()

    def _drain(self) -> None:
        while True:
            try:
                frame = self.graph.pull()
            except (av.BlockingIOError, av.EOFError):
                return
            frame.pict_type = 0
            self.out.mux(self.stream.encode(frame))

    def close(self) -> None:
        self.graph.push(None)
        self._drain()
        self.out.mux(self.stream.encode(None))


class _H264Sink:
    def __init__(self, out, width: int, height: int, rate, time_base):
        self.out = out
        self.stream = out.add_stream("libx264", rate=rate)
        self.time_base = time_base
        cc = self.stream.codec_context
        cc.width, cc.height, cc.pix_fmt, cc.time_base = width, height, "yuv420p", time_base
        cc.options = {"crf": str(CRF), "preset": "veryfast"}
        # Label the colours, so players do not guess and shift them.
        cc.colorspace, cc.color_primaries, cc.color_trc, cc.color_range = 1, 1, 1, 1
        self._waiting = None  # the last packet, until it is known if more follow
        self._ahead = None  # how much earlier than shown pictures are decoded

    def write(self, pixels: np.ndarray, pts: int) -> None:
        frame = av.VideoFrame.from_ndarray(pixels, format="bgr24").reformat(
            format="yuv420p", dst_colorspace=Colorspace.ITU709
        )
        frame.pts, frame.time_base = pts, self.time_base
        self._mux(self.stream.encode(frame))

    def _mux(self, packets) -> None:
        for packet in packets:
            if self._waiting is not None:
                self.out.mux(self._waiting)
            if self._ahead is None:
                self._ahead = packet.pts - packet.dts
            self._waiting = packet

    def close(self, end: int = 0) -> None:
        """`end` is when the last picture disappears. Without it a still ending is
        lost: screen recordings often hold one picture for seconds."""
        self._mux(self.stream.encode(None))
        if self._waiting is not None:
            if end > self._waiting.pts:
                self._waiting.duration = max(1, end - self._ahead - self._waiting.dts)
            self.out.mux(self._waiting)


class _Sound:
    """Copies AAC sound untouched and converts anything else to AAC."""

    def __init__(self, out, source):
        self.out = out
        cc = source.codec_context
        self.resampler = None
        self.next = None  # where the next piece starts, in samples
        if cc.name == "aac":
            self.stream = out.add_stream_from_template(source)
            self.stream.metadata.clear()
            return
        rate = cc.sample_rate if cc.sample_rate in (32000, 44100, 48000) else 48000
        self.stream = out.add_stream("aac", rate=rate)
        self.stream.codec_context.bit_rate = 192_000
        self.stream.codec_context.layout = "mono" if cc.layout.nb_channels == 1 else "stereo"
        self.resampler = av.AudioResampler("fltp", self.stream.codec_context.layout, rate)

    def write(self, packet) -> None:
        if self.resampler is None:
            if packet.dts is not None:
                packet.stream = self.stream
                self.out.mux(packet)
            return
        for frame in packet.decode():
            self._encode(frame)

    def _encode(self, frame) -> None:
        for piece in self.resampler.resample(frame):
            for part in self._in_line(piece):
                self.out.mux(self.stream.encode(part))

    def _in_line(self, piece) -> list:
        """Make the pieces follow each other exactly. The times in the file are
        rounded, and the encoder refuses pieces that overlap by even a little."""
        rate, parts = piece.sample_rate, []
        start = self.next if piece.pts is None else round(piece.pts * piece.time_base * rate)
        if self.next is None:
            self.next = start or 0
        gap = start - self.next if start is not None else 0
        if gap < -rate // 5:
            return []  # this was already heard
        if gap > rate // 5:  # a real pause
            while gap > 0:
                quiet = av.AudioFrame(piece.format.name, piece.layout.name, min(gap, rate))
                for plane in quiet.planes:
                    plane.update(bytes(plane.buffer_size))
                quiet.sample_rate = rate
                parts.append(quiet)
                gap -= quiet.samples
        for part in [*parts, piece]:
            part.pts, part.time_base = self.next, Fraction(1, rate)
            self.next += part.samples
        return [*parts, piece]

    def close(self) -> None:
        if self.resampler is not None:
            self._encode(None)
            self.out.mux(self.stream.encode(None))


def export_video(
    source: str | Path,
    target: str | Path,
    layers: list[Layer],
    faces_at: Callable[[float], list[Face]],
    quality: int = 1080,
    progress: Callable[[float], None] = lambda _: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> tuple[int, int]:
    """Censor every frame and write an MP4, MOV or GIF.

    `faces_at` gives the tracked faces for a moment in the video.
    Returns (frames written, frames with a covered face).

    The result is written under a temporary name and only renamed once it is
    complete. Any error stops the export, so a raw frame is never let through.
    """
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError("The export must not replace the original file.")
    partial = partial_path(target)
    try:
        counts = _encode(source, partial, layers, faces_at, quality, progress, cancelled)
        os.replace(partial, target)
        return counts
    finally:
        partial.unlink(missing_ok=True)


def _encode(source, partial, layers, faces_at, quality, progress, cancelled) -> tuple[int, int]:
    count = with_faces = 0
    gif = partial.suffix.lower() == ".gif"
    options = {} if gif else {"movflags": "+faststart"}
    with av.open(str(source)) as inp, av.open(str(partial), "w", options=options) as out:
        if not inp.streams.video:
            raise ValueError("This file has no video in it.")
        vin = inp.streams.video[0]
        vin.codec_context.thread_type = "AUTO"
        ain = inp.streams.audio[0] if inp.streams.audio and not gif else None
        rate = vin.average_rate or vin.guessed_rate or Fraction(30)
        length = _length(inp, vin) or _measured_length(source)
        start = float((vin.start_time or 0) * vin.time_base)

        # The output size is known only after rotation, so peek at a frame.
        first = next(inp.decode(vin), None)
        if first is None:
            raise ValueError("No picture could be read from this video.")
        full_size = _upright(first).shape
        height, width = _resize_to(_upright(first), quality).shape[:2]
        inp.seek(0)

        sink = _GifSink(out, width, height) if gif else _H264Sink(out, width, height, rate, vin.time_base)
        sound = _Sound(out, ain) if ain is not None else None

        last_pts = censored = None
        shown = time = 0.0  # how long the last picture stays, and when it starts
        next_gif_time = 0.0
        for packet in inp.demux([s for s in (vin, ain) if s is not None]):
            if cancelled():
                raise Cancelled()
            if packet.stream.type == "audio":
                sound.write(packet)
                continue
            for frame in packet.decode():
                time = max(0.0, (frame.time or 0.0) - start)
                shown = float((frame.duration or 0) * vin.time_base)
                if gif and time < next_gif_time - 1e-3:
                    continue
                pixels = _upright(frame)
                if pixels.shape != full_size:
                    raise ValueError("The picture size changes part-way through this video.")
                # Censor at full size, then shrink the finished frame.
                faces = faces_at(time)
                censored = _resize_to(apply_layers(pixels, faces, layers, time), quality)
                if gif:
                    sink.write(censored, time)
                    next_gif_time = max(next_gif_time + 1 / GIF_FPS, time)
                else:
                    pts = frame.pts if frame.pts is not None else (last_pts or 0) + 1
                    if last_pts is not None and pts <= last_pts:
                        pts = last_pts + 1
                    last_pts = pts
                    sink.write(censored, pts)
                count += 1
                with_faces += any(is_covered(face, layers) for face in faces)
                if length:
                    progress(min(0.99, time / length))
        if not gif:
            sink.close(last_pts + round(shown / vin.time_base) if last_pts is not None else 0)
        else:
            if censored is not None and time + shown > next_gif_time + 0.1:
                sink.write(censored, time + shown - 1 / GIF_FPS)  # keep a still ending
            sink.close()
        if sound:
            sound.close()
    progress(1.0)
    return count, with_faces


def export_photo(target: Path, pixels, alpha, faces: list[Face], layers: list[Layer]) -> None:
    if target.suffix.lower() == ".gif":
        save_photo_gif(target, pixels, faces, layers)
    else:
        save_image(target, apply_layers(pixels, faces, layers), alpha)


def expand_paths(paths) -> Iterator[Path]:
    """Files as given, plus every supported file inside dropped folders."""
    for path in map(Path, paths):
        inside = sorted(path.iterdir()) if path.is_dir() else [path]
        yield from (p for p in inside if p.is_file() and (is_image(p) or is_video(p)))
