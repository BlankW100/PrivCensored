"""Starts PrivCensored on Windows, Linux and Mac:  python start.py

The first start downloads the libraries from PyPI, the public library of Python, into the
folder .runtime next to this file. Each file must have the checksum in requirements.lock.
Nothing outside this folder is changed. Later starts make no network connection.

This file uses only what comes with Python. Old versions of Python must be able to read
it too, to say which version is needed, so it avoids newer grammar.
"""
import argparse
import ast
import hashlib
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "requirements.lock"
RUNTIME = ROOT / ".runtime"
OLDEST, NEWEST = (3, 12), (3, 15)
WINDOWS, LINUX, MAC = sys.platform == "win32", sys.platform.startswith("linux"), sys.platform == "darwin"
MACHINE = platform.machine()
SYSTEM = f"{sys.platform}-{MACHINE}"  # one project folder may be used by two systems
DOWNLOAD_MB = {
    "win32-AMD64": 310, "win32-ARM64": 120, "linux-x86_64": 270, "linux-aarch64": 220,
    "darwin-arm64": 240, "darwin-x86_64": 200,
}
DISK_MB = 1300  # the libraries take about 700, and for a moment the downloads are there too

# Tries everything the app cannot do without. Qt loads its window plugin late and then ends
# the program without a message a user would see, so that plugin is tried here as well.
PROBE = """
import ctypes, glob, os, sys
try:
    import av, cv2, numpy, PIL.Image
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    import PySide6
except Exception as error:
    sys.exit(f"BROKEN {type(error).__name__}: {error}")
try:
    import PySide6.QtWidgets
    if sys.platform.startswith("linux") and not os.environ.get("QT_QPA_PLATFORM"):
        kinds = ["wayland*"] * bool(os.environ.get("WAYLAND_DISPLAY")) + ["xcb"]
        folder = glob.escape(f"{PySide6.__path__[0]}/Qt/plugins/platforms")
        paths = [p for k in kinds for p in glob.glob(f"{folder}/libq{k}.so")]
        problem = ImportError("Qt has no part for windows")
        for path in paths:
            try:
                ctypes.CDLL(path)
                break
            except OSError as error:
                problem = error
        else:
            raise problem
except (ImportError, OSError) as error:
    sys.exit(f"WINDOW {error}")
"""
# What the user may have told pip about the way to PyPI. The checksums hold for any place.
PIP_NETWORK = ("index-url", "extra-index-url", "trusted-host", "proxy", "cert", "client-cert", "timeout")
WINDOW_LIBRARIES = {
    "apt": "sudo apt install libxcb-cursor0 libxkbcommon-x11-0 libegl1 libgl1 libfontconfig1 libdbus-1-3 "
           "libglib2.0-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0",
    "dnf": "sudo dnf install xcb-util-cursor libxkbcommon-x11 mesa-libEGL mesa-libGL fontconfig dbus-libs glib2 "
           "xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil",
    "pacman": "sudo pacman -S --needed xcb-util-cursor libxkbcommon-x11 libglvnd fontconfig dbus glib2 "
              "xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil",
}


class Stop(Exception):
    """Something the user has to know, in plain words."""


# --- Does this PC fit? ------------------------------------------------------------


def glibc():
    """The version of the basic library of Linux, or None on systems that use another one."""
    try:
        return tuple(int(part) for part in os.confstr("CS_GNU_LIBC_VERSION").split()[1].split(".")[:2])
    except (AttributeError, IndexError, ValueError, OSError):
        return None


def problems():
    """Why the libraries cannot be set up here. Empty if all is well."""
    found, version = [], sys.version_info[:2]
    if not OLDEST <= version <= NEWEST:
        found.append(f"PrivCensored needs Python 3.{OLDEST[1]} to 3.{NEWEST[1]}. This is {platform.python_version()}. "
                     "Get one from https://www.python.org/downloads/")
    if platform.python_implementation() != "CPython" or sysconfig.get_config_var("Py_GIL_DISABLED"):
        found.append("This is a special kind of Python. Use the normal one from https://www.python.org/downloads/")
    if sys.maxsize < 2**32:
        found.append("This is a 32-bit Python. Install the 64-bit one from https://www.python.org/downloads/")
    elif SYSTEM not in DOWNLOAD_MB:
        found.append(f"The libraries do not exist for this kind of system ({SYSTEM}).")
    elif LINUX:
        # What the versions in requirements.lock need.
        least = (2, 34) if MACHINE == "x86_64" else (2, 35) if version < (3, 14) else (2, 39)
        if (glibc() or (0, 0)) < least:
            found.append(f"This Linux is too old or of another kind: it needs glibc {least[0]}.{least[1]} or newer, "
                         "for example Ubuntu 22.04." + (" On this PC, Python 3.13 may work." if least[1] == 39 else ""))
    elif MAC and 11 <= int(platform.mac_ver()[0].split(".")[0] or 0) < 14:
        found.append("PrivCensored needs macOS 14 or newer.")
    if not (importlib.util.find_spec("venv") and importlib.util.find_spec("ensurepip")):
        found.append("A part of Python is missing. On Debian, Ubuntu and Mint, install it with: "
                     f"sudo apt install python3.{version[1]}-venv")
    return found


def free_mb():
    return shutil.disk_usage(str(ROOT)).free // 10**6


# --- The private environment ------------------------------------------------------


def wanted():
    return hashlib.sha256(LOCK.read_text("utf-8").encode()).hexdigest()


def environments():
    """The finished ones for this system as (fits this version of the app, folder), best first."""
    found = []
    for ready in RUNTIME.glob("*/ready"):
        try:
            system, lock = ready.read_text("utf-8").split()
        except (OSError, ValueError):
            continue
        if system == SYSTEM:
            found.append((lock == wanted(), ready.parent))
    return sorted(found, reverse=True)


def python_in(env):
    return env / ("Scripts/python.exe" if WINDOWS else "bin/python")


def variables(**more):
    """The user's variables, without those that lead Python to other libraries."""
    unwanted = ("PYTHONHOME", "PYTHONPATH", "PYTHONSAFEPATH", "__PYVENV_LAUNCHER__")
    return {**{name: value for name, value in os.environ.items() if name not in unwanted}, **more}


def probe(env):
    """Empty if it works. "BROKEN ..." or "WINDOW ..." if not. This also notices when the
    folder was moved or copied, or its Python removed or replaced, and does not work now."""
    try:
        run = subprocess.run([str(python_in(env)), "-B", "-c", PROBE], cwd=str(ROOT), env=variables(),
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except OSError as error:
        return f"BROKEN Its Python cannot be started ({error.strerror})."
    if run.returncode == 0:
        return ""
    lines = run.stderr.decode("utf-8", "replace").strip().splitlines() or [f"Python ended with code {run.returncode}"]
    text = next((line for line in lines if line.startswith(("BROKEN ", "WINDOW "))), "BROKEN " + lines[-1])
    return text.replace(str(ROOT), "(project)").replace(str(Path.home()), "~")


def window_problem(problem):
    """The text for the user. Empty if a window can open."""
    if LINUX and not problem and not any(map(os.environ.get, ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"))):
        return "There is no screen here to open a window on. Start it from a desktop."
    if not problem:
        return ""
    command = next((WINDOW_LIBRARIES[name] for name in WINDOW_LIBRARIES if shutil.which(name)), "")
    advice = f"Install what is missing with this command, then start again:\n\n  {command}" if command else ""
    return f"The window cannot open: {problem[len('WINDOW '):]}\n{advice}".strip()


# --- Setting it up ----------------------------------------------------------------


def only_one():
    """An open, locked file, so two starts do not set up at the same time. The lock ends
    with the program, also after a crash."""
    if RUNTIME.is_symlink() or RUNTIME.is_junction():
        raise Stop("The folder .runtime is a link to another place. PrivCensored deletes old files in it, so to "
                   "keep yours safe it does not use links. Remove the link and start again.")
    try:
        RUNTIME.mkdir(exist_ok=True)
        file = open(str(RUNTIME / "lock"), "a+b")
    except OSError as error:
        raise Stop(f"PrivCensored cannot write in its own folder ({error.strerror}). "
                   "Move the folder to a place that is yours, such as Documents, and start again.")
    try:
        if WINDOWS:
            import msvcrt
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        raise Stop("PrivCensored is being set up by another start right now. Wait until that is done.")
    return file


def pip_settings(python):
    """The user's settings for pip, but only those about the network. Others could install
    more than the lock file has, or into another folder."""
    env = {name: value for name, value in variables().items() if name == "PIP_CONFIG_FILE" or name[:4] != "PIP_"}
    listed = subprocess.run([python, "-I", "-m", "pip", "config", "list"], cwd=str(RUNTIME), env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    names, found = {name: "PIP_" + name.upper().replace("-", "_") for name in PIP_NETWORK}, {}
    for line in sorted(listed.stdout.decode("utf-8", "replace").splitlines()):  # "install" comes last and counts
        key, _, value = line.partition("=")
        section, _, name = key.partition(".")
        if section in ("global", "install") and name in names:
            found[names[name]] = ast.literal_eval(value)
    found.update((name, os.environ[name]) for name in names.values() if name in os.environ)
    return {**found, "PIP_CONFIG_FILE": os.devnull, "PIP_DISABLE_PIP_VERSION_CHECK": "1"}


def run(command, lock):
    """Run a step of the setup. Of all that pip says, only the downloads are shown."""
    place = str(RUNTIME / "tmp")  # not the PC's own, which is a small memory disk on some Linux systems
    os.makedirs(place, exist_ok=True)
    env = {name: value for name, value in variables().items() if not name.startswith("PIP_")}
    env.update(TMPDIR=place, TEMP=place, TMP=place, **(pip_settings(command[0]) if "pip" in command else {}))
    # The step holds the lock too: if only this program is killed, the next start waits for the step.
    keep = {} if WINDOWS else {"pass_fds": [lock.fileno()]}
    said = []
    with subprocess.Popen(command, cwd=str(RUNTIME), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, **keep) as process:
        for line in process.stdout:
            said.append(line.decode("utf-8", "replace").rstrip())
            if said[-1].strip().startswith(("Downloading ", "Using cached ", "Installing ")):
                print("  " + said[-1].strip().split(":")[0])
    if process.returncode:
        raise Stop(explain([line for line in said if line.startswith(("WARNING", "ERROR"))] or said))


def explain(errors):
    small = "\n".join(errors).lower()
    if "winerror 112" in small or "errno 28" in small or "errno 122" in small or free_mb() < 100:
        return f"The disk is full. PrivCensored needs about {DISK_MB / 1000} GB of free space for the setup."
    if "do not match the hashes" in small:
        return "A downloaded file is not the expected one, so nothing was installed. Try again later or on another network."
    if any(sign in small for sign in ("retrying (", "connection", "proxy", "timed out", "ssl")):
        return ("PyPI could not be reached. Check your internet connection and start again. What was downloaded is kept. "
                "If your network needs a proxy, set the variable HTTPS_PROXY first.")
    if "no matching distribution" in small:
        return (f"There is no fitting library for this system and Python 3.{sys.version_info[1]}. "
                "A folder made with --pack only fits the same kind of system with the same Python version.")
    lines = errors[-6:]
    if WINDOWS and len(str(ROOT)) > 90:
        lines.append("The path of this folder is very long. Move it to a shorter one, such as C:\\PrivCensored.")
    return "The setup did not work:\n  " + "\n  ".join(lines)


def make_environment(env, lock, action, *options):
    """A new environment, and what pip then does with the libraries in it."""
    run([sys.executable, "-I", "-m", "venv", str(env)], lock)
    run([str(python_in(env)), "-I", "-X", "utf8", "-m", "pip", action, "--require-hashes", "--only-binary", ":all:",
         "--retries", "2", "--cache-dir", str(RUNTIME / "cache"), "-r", str(LOCK), *options], lock)


def leftovers():
    """Everything that is not a finished environment."""
    return [path for path in RUNTIME.iterdir() if path.is_dir() and not (path / "ready").exists()]


def remove(folders):
    for folder in folders:
        shutil.rmtree(str(folder), ignore_errors=True)


def make_room():
    if problems():
        raise Stop("\n".join(problems()))
    if free_mb() < DISK_MB:
        raise Stop(f"There is not enough free space: {free_mb()} MB, and the setup needs about {DISK_MB} MB.")
    remove(path for path in leftovers() if path.name != "cache")  # it has the finished downloads of an interrupted setup


def set_up(source, lock):
    """Build a new environment. Only when it works does it count as ready."""
    make_room()
    if source:
        print(f"Installing the libraries from {source}.")
    else:
        print(f"PrivCensored needs some libraries. Downloading about {DOWNLOAD_MB[SYSTEM]} MB from PyPI (pypi.org).\n"
              "They are kept in the folder .runtime, and take about 700 MB there. After that it works offline.")
    env = RUNTIME / f"{int(time.time()):x}"  # short, because Windows has a limit for paths
    try:
        make_environment(env, lock, "install", *(["--no-index", "--find-links", str(source)] if source else []))
        problem = probe(env)
        if problem.startswith("BROKEN"):
            raise Stop(f"The libraries were installed, but do not work on this PC: {problem[len('BROKEN '):]}")
        old = environments()
        (env / "ready").write_text(f"{SYSTEM} {wanted()}", "utf-8")
    except BaseException as error:
        remove([env])
        if isinstance(error, OSError):
            raise Stop(explain([str(error)]))
        raise
    # The old ones may still be in use, so their files are removed at the next start.
    for _, other in old:
        (other / "ready").unlink()
    remove([RUNTIME / "cache", RUNTIME / "tmp"])
    print("Setup is done.")
    return env, problem


def prepare(args):
    """The environment to use, set up first if needed, and what `probe` said about it."""
    for fits, env in environments():
        if fits and not args.reinstall:
            problem = probe(env)
            if not problem.startswith("BROKEN"):
                return env, problem
            print(f"The libraries do not work any more, so they are set up again. ({problem[len('BROKEN '):]})")
    try:
        with only_one() as lock:
            return set_up(args.source, lock)
    except Stop as error:
        tried = ((env, probe(env)) for _, env in environments())
        env, problem = next((pair for pair in tried if not pair[1].startswith("BROKEN")), (None, ""))
        if env is None or args.setup_only:
            raise
        print(f"{error}\n\nPrivCensored starts with the libraries it has. It will try again next time.")
        return env, problem


def pack(folder):
    """Download everything, for a PC without internet."""
    with only_one() as lock:
        make_room()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            # pip may be missing in the Python that runs this.
            make_environment(RUNTIME / "pack", lock, "download", "--dest", str(folder))
        except OSError as error:
            raise Stop(explain([str(error)]))
        finally:
            remove(leftovers())
    print(f"Done. On the other PC, with the same kind of system ({SYSTEM}) and Python 3.{sys.version_info[1]},\n"
          "copy this folder and the PrivCensored folder, then run:  python start.py --from FOLDER")


# --- Starting ---------------------------------------------------------------------


def start(env, files):
    """Without a console window, and going on when this program ends."""
    # The app runs in the project folder, so relative names would be wrong there.
    command = ["-m", "privcensored", *(os.path.abspath(file) for file in files)]
    if WINDOWS:
        subprocess.Popen([str(env / "Scripts" / "pythonw.exe"), *command], cwd=str(ROOT), env=variables())
    else:
        subprocess.Popen([str(python_in(env)), *command], cwd=str(ROOT), env=variables(), start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def check():
    """A report that can be shown to others: no names, no paths. Changes nothing."""
    app = re.search(r'__version__ = "(.+?)"', (ROOT / "privcensored" / "__init__.py").read_text("utf-8")).group(1)
    system = f"macOS {platform.mac_ver()[0]}" if MAC else f"{platform.system()} {platform.release()}"
    print(f"PrivCensored {app}, Python {platform.python_version()}, {system}, {MACHINE}")
    if LINUX:
        print(f"glibc: {'.'.join(map(str, glibc() or ['none']))}")
    print(f"Free space: {free_mb()} MB. Folder can be written: {'yes' if os.access(str(ROOT), os.W_OK) else 'NO'}")
    print(f"Proxy set: {'yes' if os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') else 'no'}")
    found, ready = problems(), False
    for fits, env in environments():
        problem = probe(env)
        works = not problem.startswith("BROKEN")
        ready = ready or (fits and works)
        print(f"Libraries: {'for this version' if fits else 'OLD'}, {'they work' if works else problem}")
        names = [*env.glob("lib/python*/site-packages/*.dist-info"), *env.glob("Lib/site-packages/*.dist-info")]
        print("  " + ", ".join(sorted(name.name[:-len(".dist-info")] for name in names)))
        if works and window_problem(problem):
            found.append(window_problem(problem))
    if not ready:
        print("The libraries for this version are not set up yet. The next start does that.")
    print("\n".join(f"PROBLEM: {text}" for text in found) or "No problems found.")
    return 1 if found else 0


def main():
    if sys.version_info < OLDEST:
        raise Stop(problems()[0])
    if not (LOCK.exists() and (ROOT / "privcensored" / "__init__.py").exists()):
        raise Stop("Files of PrivCensored are missing next to start.py. If you opened it inside the ZIP file, "
                   "unpack the whole ZIP first and start it from the new folder.")
    parser = argparse.ArgumentParser(description="Starts PrivCensored. The first start sets it up.")
    parser.add_argument("files", nargs="*", help="photos and videos to open")
    parser.add_argument("--setup-only", action="store_true", help="set up, but do not start")
    parser.add_argument("--check", action="store_true", help="show versions and problems, change nothing")
    parser.add_argument("--reinstall", action="store_true", help="set up the libraries again")
    parser.add_argument("--pack", metavar="FOLDER", help="download the libraries for a PC without internet")
    parser.add_argument("--from", metavar="FOLDER", dest="source", help="install from such a folder")
    args = parser.parse_args()
    if args.check:
        return check()
    if args.pack:
        pack(Path(args.pack).resolve())
        return 0
    args.source = args.source and Path(args.source).resolve()
    before = environments()
    env, problem = prepare(args)
    if args.setup_only:
        return 0
    problem = window_problem(problem)
    if problem:
        raise Stop(problem)
    start(env, args.files)
    # Not after a failed setup: the next try can use its finished downloads.
    if before[:1] == [(True, env)] and not args.reinstall and leftovers():
        try:
            with only_one():
                remove(leftovers())
        except (Stop, OSError):
            pass  # next time
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace", line_buffering=True)  # old Windows consoles lack many letters
    try:
        sys.exit(main())
    except Stop as stop:
        print(f"\n{stop}")
    except KeyboardInterrupt:
        print("\nStopped. The next start goes on from here.")
    except OSError as error:
        print(f"\nThat did not work: {error}")
    if WINDOWS and sys.stdin and sys.stdin.isatty():
        try:
            input("\nPress Enter to close.")  # after a double-click the window would be gone at once
        except (EOFError, KeyboardInterrupt):
            pass
    sys.exit(1)
