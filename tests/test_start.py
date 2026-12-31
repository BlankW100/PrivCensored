"""start.py with a made-up installer, so these tests need no network and take no time."""
import ast
import os
import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest

import start

HERE = Path(__file__).resolve().parent.parent
NO_NETWORK = ["WARNING: Retrying (Retry(total=1)) after connection broken by 'NewConnectionError'",
              "ERROR: No matching distribution found for av==19.1.0"]


class Installer:
    """Stands in for venv and pip. `fails` is what pip says when it goes wrong."""

    def __init__(self):
        self.commands, self.fails = [], None

    def __call__(self, command, _lock):
        self.commands.append(command)
        if "venv" in command:
            Path(command[-1]).mkdir()
            return
        (start.RUNTIME / "cache").mkdir(exist_ok=True)
        if self.fails:
            raise self.fails if isinstance(self.fails, BaseException) else start.Stop(start.explain(self.fails))


@pytest.fixture
def pc(monkeypatch, tmp_path):
    """A PC where all is well, with the project in an empty folder."""
    lock = tmp_path / "requirements.lock"
    lock.write_text("one==1", "utf-8")
    installer, broken = Installer(), {}
    monkeypatch.setattr(start, "ROOT", tmp_path)
    monkeypatch.setattr(start, "LOCK", lock)
    monkeypatch.setattr(start, "RUNTIME", tmp_path / ".runtime")
    monkeypatch.setattr(start, "SYSTEM", "linux-x86_64")
    monkeypatch.setattr(start, "run", installer)
    monkeypatch.setattr(start, "problems", list)
    monkeypatch.setattr(start, "free_mb", lambda: 50000)
    monkeypatch.setattr(start, "probe", lambda env: broken.get(env, ""))
    clock = iter(range(10**6, 10**7))
    monkeypatch.setattr(start.time, "time", lambda: next(clock))
    return Namespace(installer=installer, broken=broken, lock=lock, runtime=tmp_path / ".runtime")


def prepare(reinstall=False, setup_only=False, source=None):
    return start.prepare(Namespace(reinstall=reinstall, setup_only=setup_only, source=source))[0]


def folders(pc):
    return {path.name for path in pc.runtime.iterdir() if path.is_dir()}


# --- Setting up ---


def test_the_first_start_sets_up_and_the_second_does_nothing(pc, capsys):
    env = prepare()
    said = capsys.readouterr().out
    assert "PyPI" in said and "270 MB" in said
    pip = pc.installer.commands[1]
    assert "--require-hashes" in pip and pip[pip.index("--only-binary") + 1] == ":all:"
    assert folders(pc) == {env.name}, "downloads are cleaned up"
    count = len(pc.installer.commands)
    assert prepare() == env and len(pc.installer.commands) == count


@pytest.mark.parametrize("failure", [NO_NETWORK, KeyboardInterrupt(), OSError(28, "No space left on device")])
def test_a_failed_setup_never_counts_as_ready(pc, failure):
    pc.installer.fails = failure
    with pytest.raises((start.Stop, KeyboardInterrupt)):
        prepare()
    assert not start.environments() and folders(pc) == {"cache"}, "finished downloads are kept"
    pc.installer.fails = None
    assert prepare() == start.environments()[0][1]


def test_a_killed_setup_is_not_used_and_cleaned_up(pc):
    half = pc.runtime / "abc"
    half.mkdir(parents=True)
    assert prepare() != half and not half.exists()


def test_libraries_that_do_not_work_are_not_marked_ready(pc, monkeypatch):
    monkeypatch.setattr(start, "probe", lambda env: "BROKEN ImportError: av")
    with pytest.raises(start.Stop, match="do not work on this PC"):
        prepare()
    assert not start.environments()


def test_an_update_without_internet_starts_with_the_old_libraries(pc, capsys):
    old = prepare()
    pc.lock.write_text("one==2", "utf-8")
    pc.installer.fails = NO_NETWORK
    assert prepare() == old
    assert "starts with the libraries it has" in capsys.readouterr().out
    with pytest.raises(start.Stop, match="could not be reached"):
        prepare(setup_only=True)
    pc.broken[old] = "BROKEN gone"
    with pytest.raises(start.Stop):
        prepare()
    pc.installer.fails = None
    new = prepare()
    assert new != old and [env for _, env in start.environments()] == [new]
    assert old.exists(), "a running app may still use it"


def test_a_failed_reinstall_keeps_what_was_there(pc):
    old = prepare()
    pc.installer.fails = NO_NETWORK
    assert prepare(reinstall=True) == old
    pc.installer.fails = None
    assert prepare(reinstall=True) != old


def test_broken_libraries_are_set_up_again(pc, capsys):
    old = prepare()
    pc.broken[old] = "BROKEN Its Python cannot be started"
    assert prepare() != old
    assert "do not work any more" in capsys.readouterr().out


def test_another_system_in_the_same_folder_is_left_alone(pc, monkeypatch):
    linux = prepare()
    monkeypatch.setattr(start, "SYSTEM", "win32-AMD64")
    windows = prepare()
    assert windows != linux and prepare() == windows
    monkeypatch.setattr(start, "SYSTEM", "linux-x86_64")
    assert prepare() == linux


def test_only_one_setup_at_a_time(pc):
    with start.only_one():
        with pytest.raises(start.Stop, match="another start"):
            prepare()
    assert prepare()


def test_a_folder_that_cannot_be_written(pc):
    pc.runtime.write_text("in the way")  # works for an administrator too, unlike taking rights away
    with pytest.raises(start.Stop, match="cannot write in its own folder"):
        prepare()


def test_a_full_disk_is_noticed_before_downloading(pc, monkeypatch):
    monkeypatch.setattr(start, "free_mb", lambda: 400)
    with pytest.raises(start.Stop, match="400 MB"):
        prepare()
    assert not pc.installer.commands


def test_pack_and_from(pc, tmp_path):
    start.pack(tmp_path / "usb")
    assert pc.installer.commands[-1][-2:] == ["--dest", str(tmp_path / "usb")]
    assert not folders(pc)
    prepare(source=tmp_path / "usb")
    assert "--no-index" in pc.installer.commands[-1] and str(tmp_path / "usb") in pc.installer.commands[-1]


# --- Messages ---


@pytest.mark.parametrize("said, message", [
    (NO_NETWORK, "HTTPS_PROXY"),
    (["ERROR: [WinError 112] 磁盘空间不足。"], "disk is full"),
    (["ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device"], "disk is full"),
    (["ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE."], "not the expected one"),
    (["ERROR: No matching distribution found for av==19.1.0"], "no fitting library"),
    (["something new"], "something new"),
])
def test_errors_in_plain_words(pc, said, message):
    assert message in start.explain(said)


@pytest.mark.parametrize("changes, message", [
    ({"version_info": (3, 11, 4)}, "3.12 to 3.15"),
    ({"version_info": (3, 16, 0)}, "3.12 to 3.15"),
    ({"maxsize": 2**31 - 1}, "32-bit"),
])
def test_a_python_that_does_not_fit(monkeypatch, changes, message):
    for name, value in changes.items():
        monkeypatch.setattr(sys, name, value)
    assert any(message in text for text in start.problems())


def test_a_system_that_does_not_fit(monkeypatch):
    monkeypatch.setattr(start, "SYSTEM", "linux-armv7l")
    assert "linux-armv7l" in start.problems()[0]
    monkeypatch.setattr(start, "LINUX", True)
    monkeypatch.setattr(start, "SYSTEM", "linux-x86_64")
    for version in ((2, 31), None):
        monkeypatch.setattr(start, "glibc", lambda: version)
        assert "glibc 2.3" in start.problems()[0]


def test_a_python_without_venv(monkeypatch):
    monkeypatch.setattr(start.importlib.util, "find_spec", lambda name: None if name == "ensurepip" else True)
    assert f"python3.{sys.version_info[1]}-venv" in start.problems()[-1]


def test_missing_window_libraries_give_the_command(monkeypatch):
    monkeypatch.setattr(start, "LINUX", True)
    for tool, package in (("apt", "libxcb-cursor0"), ("dnf", "xcb-util-cursor"), ("pacman", "xcb-util-cursor")):
        monkeypatch.setattr(start.shutil, "which", lambda name: name == tool)
        text = start.window_problem("WINDOW libxcb-cursor.so.0: cannot open shared object file")
        assert "libxcb-cursor.so.0" in text and f"sudo {tool}" in text and package in text
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    assert "no screen" in start.window_problem("")
    monkeypatch.setenv("DISPLAY", ":0")
    assert start.window_problem("") == ""


# --- The rest ---


def test_steps_are_run_and_their_errors_told(monkeypatch, tmp_path, capfd):
    monkeypatch.setattr(start, "RUNTIME", tmp_path)
    with open(tmp_path / "lock", "wb") as lock:
        start.run([sys.executable, "-c", "print('Collecting a'); print('  Downloading a.whl (3 MB)')"], lock)
        assert capfd.readouterr().out.strip() == "Downloading a.whl (3 MB)"
        with pytest.raises(start.Stop, match="ERROR: odd"):
            start.run([sys.executable, "-c", "print('ERROR: odd'); raise SystemExit(1)"], lock)


def test_a_removed_python_is_noticed(tmp_path):
    assert start.probe(tmp_path).startswith("BROKEN")


def test_the_app_starts_with_whole_paths_and_clean_variables(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(start.subprocess, "Popen", lambda command, **more: seen.append((command, more)))
    monkeypatch.setenv("PYTHONPATH", "/other")
    monkeypatch.setenv("KEPT", "1")
    monkeypatch.chdir(tmp_path)
    start.start(tmp_path, ["photo 1.jpg"])
    (command, more), = seen
    assert command[1:] == ["-m", "privcensored", os.path.join(os.getcwd(), "photo 1.jpg")]
    assert more["cwd"] == str(HERE) and "PYTHONPATH" not in more["env"] and more["env"]["KEPT"] == "1"


def test_check_changes_nothing_and_tells_nothing_personal(monkeypatch, tmp_path, capsys):
    (tmp_path / "privcensored").mkdir()
    (tmp_path / "privcensored" / "__init__.py").write_text('__version__ = "9.9"\n')
    monkeypatch.setattr(start, "ROOT", tmp_path)
    monkeypatch.setattr(start, "RUNTIME", tmp_path / ".runtime")
    monkeypatch.setenv("HTTPS_PROXY", "http://anna:secret@proxy")
    before = sorted(tmp_path.rglob("*"))
    start.check()
    said = capsys.readouterr().out
    assert "PrivCensored 9.9" in said and "Proxy set: yes" in said
    assert not any(word in said for word in (str(tmp_path), str(Path.home()) + os.sep, "anna", "secret"))
    assert sorted(tmp_path.rglob("*")) == before


def test_old_pythons_can_read_it():
    text = (HERE / "start.py").read_text("utf-8")
    tree = ast.parse(text, feature_version=(3, 7))
    names = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert names <= sys.stdlib_module_names
    assert ".venv" not in text, "that folder belongs to run.bat"


def test_the_lock_file_covers_the_requirements():
    lock = (HERE / "requirements.lock").read_text("utf-8")
    locked = {name.lower() for name in re.findall(r"^([\w-]+)==", lock, re.M)}
    wanted = {name.lower() for name in re.findall(r"^([\w-]+)", (HERE / "requirements.txt").read_text("utf-8"), re.M)}
    assert wanted <= locked
    assert all("--hash=sha256:" in part for part in re.split(r"^(?=[\w-]+==)", lock, flags=re.M)[1:])


# --- Nothing outside the folder, nothing that is not in the lock file ---


def test_a_link_as_runtime_folder_is_refused(pc, tmp_path):
    photos = tmp_path / "mine" / "photos"
    photos.mkdir(parents=True)
    try:
        pc.runtime.symlink_to(tmp_path / "mine", target_is_directory=True)
    except OSError:
        pytest.skip("Windows allows links only to administrators")
    for step in (prepare, lambda: start.pack(tmp_path / "usb")):
        with pytest.raises(start.Stop, match="is a link"):
            step()
    assert photos.exists() and not pc.installer.commands


def test_only_the_network_settings_of_pip_are_kept(monkeypatch, tmp_path):
    for name in [name for name in os.environ if name.startswith("PIP_")]:
        monkeypatch.delenv(name)
    config = tmp_path / "pip.conf"
    config.write_text("[global]\nindex-url = https://mirror.example/simple\nproxy = http://a:1\ntarget = /other\n"
                      "[install]\nproxy = http://b:2\nrequirement = more.txt\n", "utf-8")
    monkeypatch.setattr(start, "RUNTIME", tmp_path)
    monkeypatch.setenv("PIP_CONFIG_FILE", str(config))
    monkeypatch.setenv("PIP_PYTHON", "/another/python")
    monkeypatch.setenv("PIP_TARGET", "/other")
    monkeypatch.setenv("PIP_TIMEOUT", "99")
    settings = start.pip_settings(sys.executable)
    assert settings["PIP_INDEX_URL"] == "https://mirror.example/simple" and settings["PIP_PROXY"] == "http://b:2"
    assert settings["PIP_TIMEOUT"] == "99" and settings["PIP_CONFIG_FILE"] == os.devnull
    assert not {"PIP_TARGET", "PIP_REQUIREMENT", "PIP_PYTHON"} & set(settings)
    seen = "import os; print('Downloading', sorted(n for n in os.environ if n[:4] == 'PIP_'))"
    said = []
    monkeypatch.setattr("builtins.print", said.append)
    with open(tmp_path / "lock", "wb") as lock:
        start.run([sys.executable, "-c", seen], lock)
    assert said == ["  Downloading []"]


def test_start_py_alone_says_to_unpack_the_zip(pc, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["start.py"])
    with pytest.raises(start.Stop, match="unpack the whole ZIP"):
        start.main()
    assert not pc.runtime.exists()


def test_downloads_are_kept_until_an_update_worked(pc, monkeypatch, tmp_path):
    (tmp_path / "privcensored").mkdir()
    (tmp_path / "privcensored" / "__init__.py").touch()
    monkeypatch.setattr(sys, "argv", ["start.py"])
    monkeypatch.setattr(start, "window_problem", lambda problem: "")
    monkeypatch.setattr(start, "start", lambda env, files: None)
    old = prepare()
    pc.lock.write_text("one==2", "utf-8")
    pc.installer.fails = NO_NETWORK
    start.main()
    assert folders(pc) == {old.name, "cache"}
    pc.installer.fails = None
    start.main()
    start.main()
    assert folders(pc) == {start.environments()[0][1].name}, "the old libraries go at the start after that"


@pytest.mark.skipif(not start.LINUX, reason="only Linux looks for the window part itself")
def test_brackets_in_the_folder_name(monkeypatch, tmp_path):
    plugins = tmp_path / "a [1]" / "PySide6" / "Qt" / "plugins" / "platforms"
    plugins.mkdir(parents=True)
    (plugins / "libqxcb.so").write_text("not a library")
    for name in ("av", "cv2", "numpy", "PIL", "PIL/Image", "PySide6", "PySide6/QtWidgets",
                 "cryptography/hazmat/primitives/ciphers/aead"):
        module = tmp_path / "a [1]" / f"{name}/__init__.py"
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("AESGCM = 1")
    monkeypatch.setattr(start, "ROOT", tmp_path / "a [1]")
    monkeypatch.setattr(start, "python_in", lambda env: sys.executable)
    for name in ("QT_QPA_PLATFORM", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    assert re.match("WINDOW .*libqxcb.so", start.probe(tmp_path))
