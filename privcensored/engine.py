"""Runs the models, on the processor or on the graphics card.

OpenCV runs them on the processor. If onnxruntime-directml is installed, any
DirectX 12 graphics card can take over the heavy full-picture searches. Both
give the same results. The card is used only after a test has shown that it
gives the right answers and is faster.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

MODELS = Path(__file__).parent / "models"
GPU_PROVIDER = "DmlExecutionProvider"
# A laptop often has two graphics chips. Try to get the fast one.
CARDS = ({"performance_preference": "high_performance", "device_filter": "gpu"}, {"device_id": "1"}, {"device_id": "0"})


@dataclass(frozen=True)
class GpuTest:
    usable: bool
    text: str
    card: int = 0  # index in CARDS


_lock = threading.Lock()
_result: GpuTest | None = None


class _CardModel:
    """One model on the graphics card, shared by all searches, one at a time."""

    _loaded: dict[str, _CardModel] = {}

    def __init__(self, name: str, card: int):
        import onnxruntime as ort

        ort.disable_telemetry_events()  # this app reports nothing to anyone
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.enable_mem_pattern = False  # DirectML needs these two
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(MODELS / name), options, providers=[(GPU_PROVIDER, CARDS[card]), "CPUExecutionProvider"]
        )
        if GPU_PROVIDER not in self.session.get_providers():
            raise RuntimeError("it could not be started")
        self.input = self.session.get_inputs()[0].name
        self.lock = threading.Lock()

    def run(self, blob: np.ndarray):
        with self.lock:
            return self.session.run(None, {self.input: blob})

    @classmethod
    def get(cls, name: str, card: int) -> _CardModel:
        with _lock:
            if name not in cls._loaded:
                cls._loaded[name] = cls(name, card)
            return cls._loaded[name]


class Net:
    """One model. Not to be shared between threads."""

    def __init__(self, name: str, gpu: bool = False):
        self._cpu = cv2.dnn.readNetFromONNX(np.frombuffer((MODELS / name).read_bytes(), np.uint8))
        self._names = self._cpu.getUnconnectedOutLayersNames()
        self._card = None
        if gpu and (test := gpu_test()).usable:
            try:
                self._card = _CardModel.get(name, test.card)
            except Exception:
                pass  # keep going on the processor

    def run(self, blob: np.ndarray, whole: bool = False):
        """`whole` marks full pictures. Small crops change size all the time,
        which graphics cards are slow at, so those stay on the processor."""
        if self._card and whole:
            try:
                return self._card.run(blob)
            except Exception:  # for example the driver was reset
                self._card = None
        self._cpu.setInput(blob)
        return self._cpu.forward(self._names)


# --- Is the graphics card any good? --------------------------------------------


def gpu_test() -> GpuTest:
    """Try the graphics card once. This happens in a separate process, because a
    faulty driver can take the whole program down."""
    global _result
    with _lock:
        if _result is None:
            _result = _ask_other_process()
        return _result


def _ask_other_process() -> GpuTest:
    try:
        done = subprocess.run(
            [sys.executable, "-m", "privcensored.engine"], cwd=Path(__file__).parent.parent,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return GpuTest(**json.loads(done.stdout.strip().splitlines()[-1]))
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, IndexError):
        return GpuTest(False, "The graphics card test did not finish, so the processor is used.")


def _time(run, blob: np.ndarray):
    run(blob)  # the first run is slow
    start = perf_counter()
    for _ in range(8):
        result = run(blob)
    return (perf_counter() - start) / 8 * 1000, result


def _test_here() -> GpuTest:
    try:
        import onnxruntime as ort
    except Exception:
        return GpuTest(False, "The graphics card add-on is not installed.")
    if GPU_PROVIDER not in ort.get_available_providers():
        return GpuTest(False, "No usable graphics card was found.")
    blob = np.random.default_rng(0).uniform(0, 255, (1, 3, 480, 640)).astype(np.float32)
    cpu_ms, right = _time(Net("centerface.onnx").run, blob)
    best, wrong, problem = None, False, ""
    for card in range(len(CARDS)):
        try:
            ms, result = _time(_CardModel("centerface.onnx", card).run, blob)
        except Exception as error:
            problem = problem or str(error)
            continue
        if any(np.abs(a - b).max() > 0.05 for a, b in zip(result, right)):
            wrong = True
        elif best is None or ms < best[0] * 0.8:
            best = ms, card
    if best is None:
        if wrong:
            return GpuTest(False, "The graphics card gave different results, so it is not used.")
        return GpuTest(False, f"The graphics card could not be used: {problem[:200]}")
    speeds = f"{best[0]:.0f} ms per picture, processor {cpu_ms:.0f} ms"
    if best[0] > cpu_ms * 0.85:
        return GpuTest(False, f"The graphics card is not faster on this PC ({speeds}), so it is not used.")
    return GpuTest(True, f"The graphics card works: {speeds}.", best[1])


if __name__ == "__main__":
    print(json.dumps(asdict(_test_here())))
