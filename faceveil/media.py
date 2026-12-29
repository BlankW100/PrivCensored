"""Reading and writing images and videos.

Exports are always new files. Nothing from the original's metadata (location,
device, dates, embedded thumbnails) is carried over.
"""
from __future__ import annotations

import io
import os
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator

import av
import cv2
import numpy as np
from av.video.reformatter import Colorspace
from PIL import Image, ImageCms, ImageOps

from .detector import Face, FaceDetector, HoldFilter
from .effects import Layer, apply_layers

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
# Sound formats that can go into an MP4 untouched.
COPY_AUDIO = {"aac", "mp3"}
QUALITY = {"High": 18, "Balanced": 22, "Small file": 27}


class Cancelled(Exception):
    pass


def is_image(path) -> bool:
    return Path(path).suffix.lower() in IMAGE_TYPES


def is_video(path) -> bool:
    return Path(path).suffix.lower() in VIDEO_TYPES


def output_path(source: str | Path, folder: str | Path) -> Path:
    """A free file name such as 'clip_censored.mp4'. Never an existing file."""
    source, folder = Path(source), Path(folder)
    suffix = ".mp4" if is_video(source) else source.suffix.lower()
    candidate = folder / f"{source.stem}_censored{suffix}"
    number = 2
    while candidate.exists():
        candidate = folder / f"{source.stem}_censored_{number}{suffix}"
        number += 1
    return candidate


def _partial(target: Path) -> Path:
    return target.with_name(f"{target.stem}.partial{target.suffix}")


# --- Images -----------------------------------------------------------------


def load_image(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (BGR pixels, transparency or None), turned the right way up."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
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
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), alpha


def save_image(path: str | Path, pixels: np.ndarray, alpha: np.ndarray | None = None) -> None:
    path = Path(path)
    im = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
    kind = path.suffix.lower()
    if alpha is not None and kind not in (".jpg", ".jpeg"):
        im.putalpha(Image.fromarray(alpha))
    options = {
        ".jpg": {"quality": 95, "subsampling": 0},
        ".jpeg": {"quality": 95, "subsampling": 0},
        ".webp": {"quality": 95},
    }.get(kind, {})
    partial = _partial(path)
    try:
        im.save(partial, **options)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


# --- Videos -----------------------------------------------------------------


def _upright(frame: av.VideoFrame) -> np.ndarray:
    """Decode to BGR and apply the rotation phones store as metadata."""
    pixels = frame.to_ndarray(format="bgr24")
    turns = round((getattr(frame, "rotation", 0) or 0) / 90) % 4
    return np.ascontiguousarray(np.rot90(pixels, turns)) if turns else pixels


class VideoReader:
    """Random access for the preview."""

    def __init__(self, path: str | Path):
        self.container = av.open(str(path))
        if not self.container.streams.video:
            self.container.close()
            raise ValueError("This file has no video in it.")
        self.stream = self.container.streams.video[0]
        self.stream.codec_context.thread_type = "AUTO"
        self.start = float((self.stream.start_time or 0) * self.stream.time_base)
        self.duration = self._duration()

    def _duration(self) -> float:
        if self.stream.duration:
            return float(self.stream.duration * self.stream.time_base)
        return (self.container.duration or 0) / av.time_base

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
        return _upright(last)

    def close(self) -> None:
        self.container.close()


def _pad_even(pixels: np.ndarray) -> np.ndarray:
    h, w = pixels.shape[:2]
    if h % 2 or w % 2:
        pixels = cv2.copyMakeBorder(pixels, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
    return pixels


def export_video(
    source: str | Path,
    target: str | Path,
    layers: list[Layer],
    detector: FaceDetector,
    crf: int = 18,
    progress: Callable[[float], None] = lambda _: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> tuple[int, int]:
    """Censor every frame and write an MP4 with sound.

    Returns (frames written, frames that had a face).

    The result is written under a temporary name and only renamed once it is
    complete. Any error stops the export, so a raw frame is never let through.
    """
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError("The export must not replace the original file.")
    partial = _partial(target)
    try:
        counts = _encode(source, partial, layers, detector, crf, progress, cancelled)
        os.replace(partial, target)
        return counts
    finally:
        partial.unlink(missing_ok=True)


def _encode(source, partial, layers, detector, crf, progress, cancelled) -> tuple[int, int]:
    hold = HoldFilter()
    count = with_faces = 0
    with av.open(str(source)) as inp, av.open(str(partial), "w", options={"movflags": "+faststart"}) as out:
        if not inp.streams.video:
            raise ValueError("This file has no video in it.")
        vin = inp.streams.video[0]
        vin.codec_context.thread_type = "AUTO"
        ain = inp.streams.audio[0] if inp.streams.audio else None
        rate = vin.average_rate or vin.guessed_rate or Fraction(30)
        length = float(vin.duration * vin.time_base) if vin.duration else (inp.duration or 0) / av.time_base
        start = float((vin.start_time or 0) * vin.time_base)

        # The output size is known only after rotation, so peek at a frame.
        first = next(inp.decode(vin), None)
        if first is None:
            raise ValueError("No picture could be read from this video.")
        height, width = _pad_even(_upright(first)).shape[:2]
        inp.seek(0)

        vout = out.add_stream("libx264", rate=rate)
        cc = vout.codec_context
        cc.width, cc.height, cc.pix_fmt = width, height, "yuv420p"
        cc.time_base = vin.time_base
        cc.options = {"crf": str(crf), "preset": "veryfast"}
        # Label the colours, so players do not guess and shift them.
        cc.colorspace, cc.color_primaries, cc.color_trc, cc.color_range = 1, 1, 1, 1

        aout = resampler = None
        copy_audio = False
        if ain is not None:
            copy_audio = ain.codec_context.name in COPY_AUDIO
            if copy_audio:
                aout = out.add_stream_from_template(ain)
                aout.metadata.clear()
            else:
                sample_rate = ain.codec_context.sample_rate
                sample_rate = sample_rate if sample_rate in (32000, 44100, 48000) else 48000
                aout = out.add_stream("aac", rate=sample_rate)
                aout.codec_context.bit_rate = 192_000
                aout.codec_context.layout = "mono" if ain.codec_context.layout.nb_channels == 1 else "stereo"
                resampler = av.AudioResampler("fltp", aout.codec_context.layout, sample_rate)

        def encode_audio(frame):
            for piece in resampler.resample(frame):
                out.mux(aout.encode(piece))

        last_pts = None
        for packet in inp.demux([s for s in (vin, ain) if s is not None]):
            if cancelled():
                raise Cancelled()
            if packet.stream.type == "audio":
                if copy_audio:
                    if packet.dts is not None:
                        packet.stream = aout
                        out.mux(packet)
                else:
                    for frame in packet.decode():
                        encode_audio(frame)
                continue
            for frame in packet.decode():
                pixels = _pad_even(_upright(frame))
                if pixels.shape[:2] != (height, width):
                    raise ValueError("The picture size changes part-way through this video.")
                time = max(0.0, (frame.time or 0.0) - start)
                faces = hold.update(detector.detect(pixels), time)
                censored = apply_layers(pixels, faces, layers, time, is_video=True)
                new = av.VideoFrame.from_ndarray(censored, format="bgr24").reformat(
                    format="yuv420p", dst_colorspace=Colorspace.ITU709
                )
                pts = frame.pts if frame.pts is not None else (last_pts or 0) + 1
                if last_pts is not None and pts <= last_pts:
                    pts = last_pts + 1
                new.pts, new.time_base, last_pts = pts, vin.time_base, pts
                out.mux(vout.encode(new))
                count += 1
                with_faces += bool(faces)
                if length:
                    progress(min(0.99, time / length))
        out.mux(vout.encode(None))
        if ain is not None and not copy_audio:
            encode_audio(None)
            out.mux(aout.encode(None))
    progress(1.0)
    return count, with_faces


def export_image(source, target, layers: list[Layer], faces: list[Face]) -> None:
    pixels, alpha = load_image(source)
    save_image(target, apply_layers(pixels, faces, layers), alpha)


def expand_paths(paths) -> Iterator[Path]:
    """Files as given, plus every supported file inside dropped folders."""
    for path in map(Path, paths):
        inside = sorted(path.iterdir()) if path.is_dir() else [path]
        yield from (p for p in inside if p.is_file() and (is_image(p) or is_video(p)))
