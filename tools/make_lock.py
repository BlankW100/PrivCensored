"""Writes requirements.lock again, after a change in requirements.txt or for newer libraries.

    python tools/make_lock.py             keep the versions that still fit
    python tools/make_lock.py --upgrade   take the newest that fit

Needs uv (https://docs.astral.sh/uv) and internet. The lock file holds one exact version
and the checksums of every library, for all systems at once. Afterwards this script checks
that each system and Python version can really be installed from it. Commit both files.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHONS = ("3.12", "3.13", "3.14", "3.15")
SYSTEMS = {
    "Windows x64": "x86_64-pc-windows-msvc",
    "Windows ARM": "aarch64-pc-windows-msvc",
    "Linux x64": "x86_64-manylinux_2_34",  # Ubuntu 22.04 has glibc 2.35
    "Linux ARM": "aarch64-manylinux_2_35",
    "Mac Apple chip": "aarch64-apple-darwin",
    "Mac Intel": "x86_64-apple-darwin",
}


def uv(*options: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": "14.0"}
    command = ["uv", "pip", "compile", "--quiet", "--no-config", "--only-binary", ":all:", *options]
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)


def main() -> int:
    made = uv("requirements.txt", "-o", "requirements.lock", "--universal", "--python-version", PYTHONS[0],
              "--generate-hashes", "--no-annotate", "--custom-compile-command", "python tools/make_lock.py", *sys.argv[1:])
    if made.returncode:
        print(made.stderr)
        return 1
    bad = 0
    for name, system in SYSTEMS.items():
        for python in PYTHONS:
            if name == "Linux ARM" and python >= "3.14":
                system = "aarch64-manylinux_2_39"  # Qt has nothing for older systems here
            tried = uv("requirements.lock", "--python-platform", system, "--python-version", python, "--no-header")
            bad += tried.returncode != 0
            print(f"{name}, Python {python}: {'ok' if tried.returncode == 0 else tried.stderr}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
