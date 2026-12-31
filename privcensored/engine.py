"""Runs the models. Picks the fastest way this PC offers, by itself.

1. OpenVINO on the processor, for the large 18+ model. It uses an INT8 copy
   (`*_int8.xml`): the numbers take 8 bits instead of 32, which recent processors
   calculate several times faster. One copy serves all searches at once.
2. OpenCV on the processor, for the small models. They were not faster with 1,
   and their INT8 copies missed faint faces and parts. It also takes over the
   large model if 1 does not work on this PC.
3. The graphics card, only if the user turns it on and a test shows that it
   gives the right answers and is faster.

Everything is an ordinary Python package inside the app's own folder. Nothing
needs administrator rights, a driver install or a change to PATH.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

import cv2
import numpy as np

from .power import no_crash_dumps
from .report import note

MODELS = Path(__file__).parent / "models"
GPU_PROVIDER = "DmlExecutionProvider"
# A laptop often has two graphics chips. Try to get the fast one first. The last
# way reaches chips by Intel only.
CARDS = (
    {"performance_preference": "high_performance", "device_filter": "gpu"}, {"device_id": "1"}, {"device_id": "0"},
    {"openvino": "GPU"},
)


@dataclass(frozen=True)
class GpuTest:
    usable: bool
    text: str
    card: int = 0  # index in CARDS


_lock = threading.Lock()
_result: GpuTest | None = None


# --- Processor, fast ------------------------------------------------------------


def _load_openvino():
    """OpenVINO, or None. Its package for usage statistics is kept out: loading
    it is enough to make it call home, and this app stays offline."""
    if "openvino" not in sys.modules:
        sys.modules["openvino_telemetry"] = None
    try:
        import openvino
    except Exception:
        return None
    return openvino


def summary(result) -> np.ndarray:
    """The strongest answer for each class."""
    first = result[0][0]
    return first[4:].max(1) if first.ndim == 2 else np.array([first.max()])


def reference(name: str) -> tuple[np.ndarray, np.ndarray]:
    """A photo of an astronaut (NASA, public domain), prepared for this model,
    and what the full model sees in it."""
    with np.load(MODELS / "check.npz") as data:
        size = 640 if "640" in name else 320
        photo = cv2.resize(data["photo"], (size, size), interpolation=cv2.INTER_LINEAR)
        scale = 1.0 if name == "centerface" else 1 / 255
        return cv2.dnn.blobFromImage(photo, scale, swapRB=True), data[name]


class _FastModel:
    """An INT8 model, loaded once and shared by all threads.

    `streams` True is for videos: many pictures at the same time, one thread
    each. False is for photos: one picture, spread over all threads.
    """

    _loaded: dict[tuple, _FastModel | None] = {}
    _loading = threading.Lock()

    def __init__(self, path: Path, streams: bool):
        openvino = _load_openvino()
        if openvino is None:
            raise RuntimeError("OpenVINO is not installed")
        self.streams = streams
        threads = os.cpu_count() or 1
        core = openvino.Core()
        self._model = core.compile_model(core.read_model(path), "CPU", {
            "INFERENCE_NUM_THREADS": threads, "NUM_STREAMS": threads if streams else 1, "ENABLE_CPU_PINNING": False,
            "ENABLE_HYPER_THREADING": True,  # it would use only half the threads otherwise
        })
        self._free: queue.SimpleQueue = queue.SimpleQueue()
        self._check(path.name.split(".")[0].replace("_int8", ""))

    def _check(self, name: str) -> None:
        """Does it recognise a known picture on this processor? A wrong engine
        does not crash, it quietly finds nothing, and then nothing is covered."""
        blob, right = reference(name)
        if np.abs(summary(self.run(blob)) - right).max() > 0.15:
            raise RuntimeError("wrong results on this processor")

    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        try:
            request = self._free.get_nowait()
        except queue.Empty:
            request = self._model.create_infer_request()
        try:
            result = request.infer([blob], share_inputs=True, share_outputs=True)
            return [np.array(result[i]) for i in range(len(self._model.outputs))]
        finally:
            self._free.put(request)

    @classmethod
    def get(cls, name: str, streams: bool) -> _FastModel | None:
        """None if this PC or this model cannot do it."""
        path = MODELS / name.replace(".onnx", "_int8.xml")
        if not path.exists():
            return None
        with cls._loading:
            if (path, streams) not in cls._loaded:
                try:
                    cls._loaded[path, streams] = cls(path, streams)
                except Exception:
                    cls._loaded[path, streams] = None
            return cls._loaded[path, streams]


# --- Graphics card --------------------------------------------------------------


class _CardModel:
    """One model on the graphics card. Only for the helper process, see `Card`."""

    def __init__(self, name: str, card: dict):
        if "openvino" in card:
            openvino = _load_openvino()
            if openvino is None:
                raise RuntimeError("OpenVINO is not installed")
            core = openvino.Core()
            request = core.compile_model(core.read_model(MODELS / name), card["openvino"]).create_infer_request()
            count = len(request.model_outputs)
            self.run = lambda blob: [np.array(request.infer([blob])[i]) for i in range(count)]
            return
        import onnxruntime as ort

        ort.disable_telemetry_events()  # this app reports nothing to anyone
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.enable_mem_pattern = False  # DirectML needs these two
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            str(MODELS / name), options, providers=[(GPU_PROVIDER, card), "CPUExecutionProvider"]
        )
        if GPU_PROVIDER not in session.get_providers():
            raise RuntimeError("it could not be started")
        self.run = lambda blob: session.run(None, {session.get_inputs()[0].name: blob})


class Card:
    """The graphics card, for all searches together.

    It works in a process of its own. A driver can hang or crash, and inside the
    app that would freeze the window or end the program. Here only the helper
    ends, and the processor takes over. Pictures reach it through a pipe, so
    nothing is written to the disk.
    """

    def __init__(self, card: dict):
        self._card = card
        self._free = threading.Lock()  # one picture at a time, also while loading
        self._process: subprocess.Popen | None = None
        self._loaded: set[str] = set()
        self.failed = False

    def run(self, name: str, blob: np.ndarray) -> list[np.ndarray] | None:
        """None if the card is busy or does not work. Then the caller uses the
        processor, which is faster than waiting."""
        if self.failed or not self._free.acquire(blocking=False):
            return None
        try:
            return self._ask(name, blob)
        except Exception as error:
            self.failed = True
            note(f"graphics card stopped ({type(error).__name__}: {error}), using the processor")
            if self._process:
                self._process.kill()
            return None
        finally:
            self._free.release()

    def _ask(self, name: str, blob: np.ndarray) -> list[np.ndarray]:
        if self._process is None:
            self._process = _start_helper("serve", json.dumps(self._card), stdin=subprocess.PIPE)
        # The first picture includes loading. A driver can hang forever.
        limit = threading.Timer(20 if name in self._loaded else 120, self._process.kill)
        limit.start()
        try:
            _send(self._process.stdin, {"model": name}, [blob])
            answer, arrays = _receive(self._process.stdout)
        finally:
            limit.cancel()
        if "error" in answer:
            raise RuntimeError(answer["error"])
        self._loaded.add(name)
        return arrays

    def close(self) -> None:
        self.failed = True
        if self._process:
            self._process.kill()


_cards: dict[int, Card] = {}


def _the_card(number: int) -> Card:
    with _lock:
        if number not in _cards:
            _cards[number] = Card(CARDS[number])
        return _cards[number]


def _start_helper(*arguments: str, **pipes) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "privcensored.engine", *arguments], cwd=Path(__file__).parent.parent,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        **pipes,
    )


def _send(pipe, message: dict, arrays: list[np.ndarray] = ()) -> None:
    arrays = [np.ascontiguousarray(array) for array in arrays]
    head = json.dumps({**message, "arrays": [(array.shape, array.dtype.str) for array in arrays]}).encode()
    pipe.write(len(head).to_bytes(4, "little") + head)
    for array in arrays:
        pipe.write(array.data)
    pipe.flush()


def _receive(pipe) -> tuple[dict, list[np.ndarray]]:
    def exactly(size: int) -> bytes:
        data = pipe.read(size)
        if len(data) < size:
            raise EOFError("the other process ended")
        return data

    message = json.loads(exactly(int.from_bytes(exactly(4), "little")))
    return message, [
        np.frombuffer(bytearray(exactly(int(np.prod(shape)) * np.dtype(kind).itemsize)), kind).reshape(shape)
        for shape, kind in message.pop("arrays")
    ]


def _serve(card: dict) -> None:
    """The helper process: answers until the app closes the pipe."""
    no_crash_dumps()  # there are pictures in its memory
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # drivers print things
    models: dict[str, _CardModel] = {}
    while True:
        try:
            message, (blob,) = _receive(sys.stdin.buffer)
        except EOFError:
            return
        try:
            name = message["model"]
            if name not in models:
                models[name] = _CardModel(name, card)
            _send(answers, {}, models[name].run(blob))
        except Exception as error:
            _send(answers, {"error": f"{type(error).__name__}: {error}"[:200]})


class Net:
    """One model, run in the best way there is. Not to be shared between threads."""

    def __init__(self, name: str, gpu: bool = False, streams: bool = False):
        self._name = name
        self._cpu = None
        self._fast = _FastModel.get(name, streams)
        self._card = _the_card(test.card) if gpu and (test := gpu_test()).usable else None

    @property
    def parallel(self) -> bool:
        """May several threads use this at the same time, and does it help?"""
        return bool(self._fast and self._fast.streams and not self._card)

    def run(self, blob: np.ndarray, whole: bool = False):
        """`whole` marks full pictures. Small crops change size all the time,
        which graphics cards are slow at, so those stay on the processor."""
        if self._card and whole:
            result = self._card.run(self._name, blob)
            if result is not None:
                return result
        if self._fast:
            try:
                return self._fast.run(blob)
            except Exception:
                self._fast = None
        if self._cpu is None:  # loaded late, because it takes much memory
            self._cpu = cv2.dnn.readNetFromONNX(np.frombuffer((MODELS / self._name).read_bytes(), np.uint8))
            self._names = self._cpu.getUnconnectedOutLayersNames()
        self._cpu.setInput(blob)
        return self._cpu.forward(self._names)


def engine_name() -> str:
    """How the large model runs, for the options page. Loads it, so not for the window's thread."""
    return "fast (OpenVINO, INT8)" if _FastModel.get("nudenet_640m.onnx", True) else "standard (OpenCV)"


# --- Is the graphics card any good? --------------------------------------------


def gpu_test(progress: Callable[[float, str], None] = lambda _done, _text: None) -> GpuTest:
    """Try the graphics card once. This happens in a separate process, because a
    faulty driver can take the whole program down."""
    global _result
    with _lock:
        if _result is None:
            _result = _ask_other_process(progress)
        return _result


def remember_gpu_test(card: int) -> None:
    """The card passed the test before, so do not test it again at every start."""
    global _result
    if _result is None and 0 <= card < len(CARDS):
        _result = GpuTest(True, "The graphics card passed the test before.", card)


def forget_gpu_test() -> None:
    global _result
    _result = None
    with _lock:
        while _cards:  # the user tries again, so also one that failed
            _cards.popitem()[1].close()


def _ask_other_process(progress) -> GpuTest:
    failed = GpuTest(False, "The graphics card test did not finish, so the processor is used.")
    try:
        process = _start_helper("test", stdin=subprocess.DEVNULL, text=True)
    except OSError:
        return failed
    limit = threading.Timer(180, process.kill)  # a driver can hang
    limit.start()
    try:
        for line in process.stdout:
            try:
                message = json.loads(line)
                if "done" in message:
                    progress(message["done"], message["text"])
                else:
                    failed = GpuTest(**message)  # the answer, always the last line
            except (ValueError, TypeError, KeyError):
                continue  # something a driver printed
        process.wait()
    finally:
        limit.cancel()
        process.stdout.close()
    return failed


_RUNS = 8


def _time(run, blob: np.ndarray, step):
    run(blob)  # the first run is slow
    step()
    start = perf_counter()
    for _ in range(_RUNS):
        result = run(blob)
        step()
    return (perf_counter() - start) / _RUNS * 1000, result


def _test_here(progress=lambda _done, _text: None) -> GpuTest:
    per_part, parts = _RUNS + 2, len(CARDS) + 1  # loading, a first run, the timed runs
    done, text = 0, "Measuring the processor"

    def step() -> None:
        nonlocal done
        done += 1
        progress(done / (per_part * parts), text)

    # The large model is the one worth moving, so test with that.
    name = "nudenet_640m.onnx"
    blob = np.random.default_rng(0).uniform(0, 1, (1, 3, 640, 640)).astype(np.float32)
    progress(0, text)
    plain = Net(name)
    cpu_ms, _ = _time(plain.run, blob, step)
    plain._fast = None
    right = plain.run(blob)  # by the full model, like on the card
    best, wrong, problem = None, False, ""
    for card in range(len(CARDS)):
        done, text = per_part * (card + 1) - 1, f"Trying graphics option {card + 1} of {len(CARDS)}"
        step()
        try:
            model = _CardModel(name, CARDS[card])
            step()
            ms, result = _time(model.run, blob, step)
        except Exception as error:
            problem = problem or str(error)
            continue
        if np.abs(result[0][:, 4:] - right[0][:, 4:]).max() > 0.05:
            wrong = True
        elif best is None or ms < best[0] * 0.8:
            best = ms, card
    progress(1, "Done")
    if best is None:
        if wrong:
            return GpuTest(False, "The graphics card gave different results, so it is not used.")
        return GpuTest(False, f"No graphics card could be used: {problem[:200]}")
    speeds = f"{best[0]:.0f} ms per picture, processor {cpu_ms:.0f} ms"
    if best[0] > cpu_ms * 0.85:
        return GpuTest(False, f"The graphics card is not faster on this PC ({speeds}), so it is not used.")
    return GpuTest(True, f"The graphics card works: {speeds}.", best[1])


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        _serve(json.loads(sys.argv[2]))
    else:
        answer = _test_here(lambda done, text: print(json.dumps({"done": done, "text": text}), flush=True))
        print(json.dumps(asdict(answer)), flush=True)
