"""Catches errors, crashes and freezes, and keeps a log to look into them.

The app runs in a process of its own. This small one waits for it, and if it
ends in any way but the normal one, it shows what happened. That also works for
crashes inside libraries, which Python itself cannot catch.

The log stays on this PC. It holds steps ("opened a photo, 4000x3000"), never
pictures. The user's name is removed from paths.
"""
from __future__ import annotations

import faulthandler
import os
import platform
import sys
import threading
import traceback
from datetime import datetime
from importlib import metadata
from pathlib import Path
from time import monotonic

from . import __version__
from .recovery import Session

CHILD = "PRIVCENSORED_CHILD"
FROZEN_SECONDS = 8
KEPT_REPORTS = 10
START_FAILED = 70
REASONS = {
    START_FAILED: "The program could not start. The end of the log says why.",
    0xC0000005: "A library used memory it should not have (access violation).",
    0xC0000374: "Memory was damaged by a library (heap corruption).",
    0xC0000409: "A library stopped the program because of an internal error.",
    0xC0000017: "The PC ran out of memory.",
    0xC000012D: "The PC ran out of memory.",
    0xC00000FD: "A library ran out of stack space.",
    0xCFFFFFFF: "Windows closed the program because it did not respond.",
    0x40010004: "Windows shut down or signed out.",
    1: "The program was ended from outside, for example in the Task Manager or because it did not respond.",
}


def folder() -> Path:
    """Next to the app's other data. The same place as Qt's AppDataLocation."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "PrivCensored" / "PrivCensored"


def private(text: str) -> str:
    """Without the user's name, which is part of most paths."""
    for home in {str(Path.home()), str(Path.home()).replace("\\", "/"), str(Path.home()).replace("\\", "\\\\")}:
        if len(home) > 3:
            text = text.replace(home, "~")
    return text


# --- In the app ------------------------------------------------------------------

_log = None
_lock = threading.Lock()


def note(text: str) -> None:
    """Write down a step, so a report shows what led to a problem."""
    if _log is None:
        return
    with _lock:
        try:
            _log.write(private(f"{datetime.now():%H:%M:%S}  {text}\n"))
            _log.flush()
        except (OSError, ValueError):
            pass


def start_log() -> None:
    """Begin a new log, and have crashes write to it where each thread was."""
    global _log
    try:
        folder().mkdir(parents=True, exist_ok=True)
        _log = open(folder() / "session.log", "w", encoding="utf-8", errors="replace")
        faulthandler.enable(_log, all_threads=True)
    except (OSError, RuntimeError):
        _log = None
        return
    note(f"PrivCensored {__version__} started")
    note(f"{platform.platform()}, {os.cpu_count()} threads, Python {platform.python_version()}")
    names = ("PySide6-Essentials", "opencv-python-headless", "openvino", "onnxruntime-directml", "numpy", "av")
    found = []
    for name in names:
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    note(", ".join(found))


def still_alive() -> None:
    """Called every second by the window. If the calls stop, the log gets to
    know what the program was doing instead."""
    if _log is not None:
        faulthandler.dump_traceback_later(FROZEN_SECONDS, file=_log)


def end_log() -> None:
    faulthandler.cancel_dump_traceback_later()
    note("closed normally")


def log_error(kind, error, trace) -> str:
    text = private("".join(traceback.format_exception(kind, error, trace)))
    note("ERROR\n" + text)
    return save_report(f"Something went wrong: {error}")


def read_log() -> str:
    try:
        return (folder() / "session.log").read_text("utf-8", errors="replace")
    except OSError:
        return ""


def save_report(reason: str) -> str:
    """Keep the log of this problem. Returns the text."""
    text = private(f"{reason}\n\n{read_log()}")
    try:
        place = folder() / "reports"
        place.mkdir(parents=True, exist_ok=True)
        (place / f"{datetime.now():%Y-%m-%d %H-%M-%S}.txt").write_text(text, "utf-8")
        for old in sorted(place.glob("*.txt"))[:-KEPT_REPORTS]:
            old.unlink()
    except OSError:
        pass
    return text


def reports() -> list[Path]:
    """Newest first."""
    return sorted((folder() / "reports").glob("*.txt"), reverse=True)


# --- Around the app ----------------------------------------------------------------


def explain(code: int, log: str) -> str:
    code &= 0xFFFFFFFF
    reason = REASONS.get(code) or f"The program ended unexpectedly (code 0x{code:08X})."
    if sys.platform != "win32" and code > 0xFFFFFF00:
        reason = f"The program was stopped by signal {0x100000000 - code}."
    if "Timeout (" in log.rsplit("closed normally", 1)[-1]:
        reason += " It had stopped responding before that."
    return reason


def run_and_watch(command: list[str]) -> int:
    """Run the app, and show a report if it does not end normally."""
    session, again = Session(folder() / "recovery"), False
    env = {**os.environ, CHILD: "1"}
    try:
        while True:
            started = monotonic()
            code = session.start(command, env, again)
            log = read_log()
            if code == 0 or log.rstrip().endswith("closed normally") or code & 0xFFFFFFFF == 0x40010004:
                return code
            session.remove_unfinished_exports()
            reason = explain(code, log)
            text = save_report(f"PrivCensored closed unexpectedly. {reason}")
            from .ui.report_window import show_crash  # Qt is loaded only now

            # If bringing the work back ended in a crash at once, start empty.
            keep = not (again and monotonic() - started < 20)
            if not show_crash(reason, text, keep):
                return code
            again = keep
    finally:
        session.end()
