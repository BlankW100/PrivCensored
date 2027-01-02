"""Where the covered live picture goes: a recording, or a virtual camera for other programs.

A virtual camera looks like a webcam to Zoom, Discord, OBS and browsers. Windows and
Linux only let drivers add one, so this uses the one that OBS Studio brings (Windows)
or v4l2loopback (Linux). Both take pictures from a place in memory or a device file,
on this PC only.
"""
from __future__ import annotations

import mmap
import os
import queue
import struct
import sys
import threading
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

import av
import cv2
import numpy as np

from .media import _H264Sink, free_path, partial_path
from .report import note


class Recorder:
    """Writes an MP4. Only covered pictures ever reach the disk.

    The file is written in small closed pieces, so a crash or a power cut keeps what was
    recorded so far. At the end it is packed again as an ordinary MP4, without loss.
    """

    def __init__(self, folder: Path, size: tuple[int, int], fps: int = 30, now: datetime | None = None):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = free_path(folder, f"{now or datetime.now():PrivCensored %Y-%m-%d %H.%M.%S}", ".mp4")
        self._part, self._size = partial_path(self.path), size
        self._out = av.open(str(self._part), "w", options={"movflags": "frag_keyframe+empty_moov+default_base_moof",
                                                               "flush_packets": "1"})
        self._sink = _H264Sink(self._out, *size, fps, Fraction(1, 90000))
        self._sink.stream.codec_context.gop_size = fps * 2  # at most two seconds can be lost
        self._sink.stream.codec_context.max_b_frames = 0  # saves work, and the first picture is at 0
        self._waiting: queue.Queue = queue.Queue(maxsize=fps * 2)
        self._first: float | None = None
        self._last = -1
        self.seconds = 0.0
        self.skipped = 0  # pictures left out because the PC was too slow
        self._problem: Exception | None = None
        self._thread = threading.Thread(target=self._write, name="recording", daemon=True)
        self._thread.start()

    def send(self, picture: np.ndarray, time: float) -> None:
        if self._problem:
            raise self._problem
        self._first = time if self._first is None else self._first
        self.seconds = time - self._first
        try:
            self._waiting.put_nowait((picture, time - self._first))
        except queue.Full:
            self.skipped += 1

    def _write(self) -> None:
        try:
            while (item := self._waiting.get()) is not None:
                picture, time = item
                if picture.shape[1::-1] != self._size:  # the camera changed its size
                    picture = _fitted(picture, *self._size)
                pts = round(time * 90000)
                if pts > self._last:
                    self._sink.write(picture, pts)
                    self._last = pts
        except Exception as error:  # the disk is full, for example
            self._problem = error
            while self._waiting.get() is not None:
                pass

    def close(self) -> None:
        self._waiting.put(None)
        self._thread.join()
        try:
            self._sink.close()
        finally:
            self._out.close()
        if self._last < 0:
            self._part.unlink(missing_ok=True)
            self.path = None
            return
        try:
            self._pack()
        except Exception as error:
            note(f"recording kept as it was written: {error}")
            os.replace(self._part, self.path)
        if self._problem:
            raise OSError(f"The recording stopped early: {self._problem}")

    def _pack(self) -> None:
        whole = self.path.with_name(f"{self.path.stem}.packing.mp4")
        try:
            with av.open(str(self._part)) as inp, av.open(
                str(whole), "w", options={"movflags": "+faststart"}
            ) as out:
                source = inp.streams.video[0]
                stream = out.add_stream_from_template(source)
                for packet in inp.demux(source):
                    if packet.dts is not None:
                        packet.stream = stream
                        out.mux(packet)
            os.replace(whole, self.path)
            self._part.unlink()
        finally:
            whole.unlink(missing_ok=True)


def _fitted(picture: np.ndarray, width: int, height: int) -> np.ndarray:
    """The whole picture in this size, with dark edges if the shape is different."""
    k = min(width / picture.shape[1], height / picture.shape[0])
    w, h = max(1, round(picture.shape[1] * k)), max(1, round(picture.shape[0] * k))
    result = np.zeros((height, width, 3), np.uint8)
    y, x = (height - h) // 2, (width - w) // 2
    result[y : y + h, x : x + w] = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA)
    return result


# --- virtual camera -------------------------------------------------------------


class NoVirtualCamera(Exception):
    """There is none on this PC, or it is in use. The text says what to do."""


def virtual_camera(size: tuple[int, int], fps: int = 30) -> "ObsCamera | LoopbackCamera":
    if sys.platform == "win32":
        return ObsCamera(size, fps)
    if sys.platform == "linux":
        return LoopbackCamera(size)
    raise NoVirtualCamera(
        "On a Mac this works through OBS. Press How to.")


def has_virtual_camera() -> bool:
    if sys.platform == "win32":
        return _obs_installed()
    return sys.platform == "linux" and _loopback_device() is not None


def _obs_installed() -> bool:
    import winreg

    try:
        winreg.CloseKey(winreg.OpenKey(
            winreg.HKEY_CLASSES_ROOT, r"CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"))
        return True
    except OSError:
        return False


class ObsCamera:
    """Sends to the virtual camera of OBS Studio. OBS does not have to run.

    Its camera reads a block of shared memory: a header, and three places for pictures
    that are filled in turn.
    """

    NAME = "OBSVirtualCamVideo"
    STARTING, READY, STOPPING = 1, 2, 3
    HEADER = struct.Struct("<3I3I3I4xQ32x")  # write, read, state; offsets; type, width, height; time per picture

    def __init__(self, size: tuple[int, int], fps: int = 30, memory=None):
        if memory is None:
            if not _obs_installed():
                raise NoVirtualCamera("Needs OBS Studio (free), started once. Press How to.")
            if self._in_use():
                raise NoVirtualCamera("In use by another program. Press Stop Virtual Camera in OBS.")
        self.size = width, height = size
        self._bytes = width * height * 3 // 2
        room = lambda n: (n + 31) // 32 * 32  # noqa: E731
        self._places, end = [], room(self.HEADER.size)
        for _ in range(3):
            self._places.append(end)
            end = room(end + 32 + self._bytes)
        self.length, self._count = end, 0
        self._interval = 10_000_000 // fps  # in units of 100 ns
        self._memory = memory(end) if memory else mmap.mmap(-1, end, tagname=self.NAME)
        self._state(self.STARTING)

    @classmethod
    def _in_use(cls) -> bool:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.OpenFileMappingW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenFileMappingW(0x0004, False, cls.NAME)
        if handle:
            kernel.CloseHandle(handle)
        return bool(handle)

    def _state(self, state: int) -> None:
        self.HEADER.pack_into(
            self._memory, 0, self._count, self._count, state, *self._places, 0, *self.size, self._interval)

    def send(self, picture: np.ndarray, time: float) -> None:
        if picture.shape[1::-1] != self.size:
            picture = _fitted(picture, *self.size)
        self._count += 1
        place = self._places[self._count % 3]
        struct.pack_into("<Q", self._memory, place, perf_counter_ns())
        self._memory[place + 32 : place + 32 + self._bytes] = _nv12(picture)
        self._state(self.READY)

    def close(self) -> None:
        self._state(self.STOPPING)
        self._memory.close()


def _nv12(picture: np.ndarray) -> bytes:
    """Brightness, and then the two colours in pairs at half the size."""
    height, width = picture.shape[:2]
    planes = cv2.cvtColor(picture, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    bright, quarter = width * height, width * height // 4
    result = np.empty(bright * 3 // 2, np.uint8)
    result[:bright] = planes[:bright]
    result[bright::2] = planes[bright : bright + quarter]
    result[bright + 1 :: 2] = planes[bright + quarter :]
    return result.tobytes()


_QUERY, _FORMAT = 0x80685600, 0xC0D05605  # VIDIOC_QUERYCAP, VIDIOC_S_FMT


def _loopback_device(folder: Path = Path("/dev")) -> Path | None:
    import fcntl

    for device in sorted(folder.glob("video*")):
        try:
            handle = os.open(device, os.O_RDWR | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            answer = bytearray(104)
            fcntl.ioctl(handle, _QUERY, answer)
            if answer[:16].startswith(b"v4l2 loopback"):
                return device
        except OSError:
            continue
        finally:
            os.close(handle)
    return None


class LoopbackCamera:
    """Sends to a v4l2loopback device."""

    def __init__(self, size: tuple[int, int], device: Path | None = None):
        import fcntl

        device = device or _loopback_device()
        if device is None:
            raise NoVirtualCamera("Needs v4l2loopback. Press How to.")
        self.size = width, height = size
        self._device = os.open(device, os.O_RDWR)
        wanted = struct.pack("<I4x8I", 2, width, height, struct.unpack("<I", b"YU12")[0], 1, width,
                             width * height * 3 // 2, 1, 0)  # 2: this device takes video. 1: whole pictures
        try:
            fcntl.ioctl(self._device, _FORMAT, bytearray(wanted.ljust(208, b"\0")))
        except OSError as error:
            os.close(self._device)
            raise NoVirtualCamera(f"The virtual camera refused this picture size: {error}") from error

    def send(self, picture: np.ndarray, time: float) -> None:
        if picture.shape[1::-1] != self.size:
            picture = _fitted(picture, *self.size)
        os.write(self._device, cv2.cvtColor(picture, cv2.COLOR_BGR2YUV_I420).tobytes())

    def close(self) -> None:
        os.close(self._device)
