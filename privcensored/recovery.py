"""Keeps the work of this session, so a crash does not lose it.

What is kept: which files are open, where faces and parts were found, and the
user's settings and changes. No pictures, not even small ones.

How it is protected: AES-256-GCM. The key is random for every start and exists
only in the memory of the two PrivCensored processes, never on disk. So no other
program can read the files, and once PrivCensored has ended nobody can, the app
included. A normal end deletes them.
"""
from __future__ import annotations

import json
import os
import pickle
import secrets
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

NAME = b"PrivCensored recovery 1"
_vault: Vault | None = None


class Vault:
    """Reads and writes encrypted files in the folder of this session."""

    def __init__(self, folder: Path, key: bytes):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        self.folder, self._cipher = folder, AESGCM(key)

    def write(self, name: str, content) -> None:
        data = zlib.compress(pickle.dumps(content, protocol=5), 1)
        nonce = secrets.token_bytes(12)
        secret = nonce + self._cipher.encrypt(nonce, data, NAME + name.encode())
        half = self.folder / f"{name}.new"
        half.write_bytes(secret)
        os.replace(half, self.folder / name)

    def read(self, name: str):
        """None if there is nothing, or if it was not written with this key."""
        from cryptography.exceptions import InvalidTag

        try:
            secret = (self.folder / name).read_bytes()
            data = self._cipher.decrypt(secret[:12], secret[12:], NAME + name.encode())
        except (OSError, InvalidTag, ValueError):
            return None
        # Loading a pickle is safe here: only we can have written it.
        return pickle.loads(zlib.decompress(data))

    def keep_only(self, names: set[str]) -> None:
        for path in self.folder.iterdir():
            if path.name not in names and path.name != "lock":
                path.unlink(missing_ok=True)


# --- In the small process around the app ----------------------------------------


def _lock(path: Path):
    """An open, locked file, or None if a running PrivCensored holds it."""
    file = open(path, "a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        return None
    return file


class Session:
    """Makes the key and the folder, and cleans up."""

    def __init__(self, base: Path):
        self.key = secrets.token_bytes(32)
        self.folder: Path | None = None
        self._held = None
        try:
            base.mkdir(parents=True, exist_ok=True)
            self._remove_old(base)
            self.folder = base / secrets.token_hex(8)
            self.folder.mkdir(mode=0o700)
            self._held = _lock(self.folder / "lock")
        except OSError:
            self.folder = None

    @staticmethod
    def _remove_old(base: Path) -> None:
        """Left behind by a power cut. Nobody has the key, so they are useless."""
        for old in base.iterdir():
            held = _lock(old / "lock") if old.is_dir() else None
            if held:
                held.close()
                shutil.rmtree(old, ignore_errors=True)

    def start(self, command: list[str], env: dict, again: bool) -> int:
        """Run the app and hand it the key through a pipe, which no other
        program can read, unlike a command line or an environment variable."""
        process = subprocess.Popen(command, env=env, stdin=subprocess.PIPE)
        message = {"folder": str(self.folder or ""), "key": self.key.hex(), "again": again}
        try:
            process.stdin.write(json.dumps(message).encode() + b"\n")
            process.stdin.close()
        except OSError:
            pass  # it ended at once
        return process.wait()

    def remove_unfinished_exports(self) -> None:
        """Half-written exports of a crashed app."""
        try:
            state = Vault(self.folder, self.key).read("exports") if self.folder else None
        except Exception:
            return
        for path in state or ():
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def end(self) -> None:
        self.key = b""
        if self._held:
            self._held.close()
        if self.folder:
            shutil.rmtree(self.folder, ignore_errors=True)


# --- In the app ------------------------------------------------------------------


def take_key() -> bool:
    """Read what `Session.start` sent. True if there is work to bring back."""
    global _vault
    try:
        source = sys.stdin.buffer if sys.stdin else os.fdopen(0, "rb")
        message = json.loads(source.readline())
        if message["folder"]:
            _vault = Vault(Path(message["folder"]), bytes.fromhex(message["key"]))
        return bool(_vault) and message["again"]
    except Exception:  # started in another way, so without recovery
        _vault = None
        return False


def vault() -> Vault | None:
    return _vault


def exporting(paths: list[Path]) -> None:
    """Tell which unfinished files to remove if the app crashes now."""
    if _vault:
        try:
            _vault.write("exports", list(paths))
        except OSError:
            pass
