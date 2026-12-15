"""Build a native standalone distribution in a clean, variant-specific environment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tomllib
import venv

ROOT = Path(__file__).resolve().parents[1]


def executable(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        default_version = tomllib.load(file)["project"]["version"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--version", default=default_version)
    parser.add_argument("--log-level", choices=("INFO", "DEBUG", "WARN"), default="INFO")
    parser.add_argument("--windowed", action="store_true", help="Hide the console in a Windows build")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or sys.platform not in {"linux", "win32"}:
        parser.error("Build with native Python 3.12 on Windows or Linux")
    if platform.machine().lower() not in {"amd64", "x86_64"}:
        parser.error("Only native x64 builds are supported")
    if args.windowed and os.name != "nt":
        parser.error("--windowed is Windows-only")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[.-]?[A-Za-z0-9][A-Za-z0-9.-]*)?", args.version):
        parser.error("Use a release version such as 1.0.0 or 1.0.0-rc1")

    work = ROOT / "build" / "pyinstaller"
    output = ROOT / "dist" / "pyinstaller"
    for directory in (work, output):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)

    # The frontend is already production-ready static HTML, CSS and JavaScript.
    frontend = work / "frontend-dist"
    frontend.mkdir()
    for name in ("index.html", "app.js", "styles.css"):
        shutil.copyfile(ROOT / "app" / "static" / name, frontend / name)
    (work / "packaged-version.txt").write_text(args.version + "\n", encoding="utf-8")

    environment = work / "venv"
    venv.EnvBuilder(with_pip=True).create(environment)
    python = executable(environment)
    def run(*command, env=None):
        subprocess.run([str(python), *map(str, command)], cwd=ROOT, env=env, check=True)

    run("-m", "pip", "install", "--only-binary=:all:", "-r", ROOT / "packaging" / f"requirements-{args.variant}.txt")
    run("-m", "pip", "check")
    env = dict(os.environ, LAWYER_PACKAGING_BUILD=str(work), LAWYER_PACKAGING_VARIANT=args.variant,
               LAWYER_PACKAGING_WINDOWED="1" if args.windowed else "0")
    run("-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", args.log_level,
        "--distpath", output, "--workpath", work / "pyinstaller", ROOT / "packaging" / "lawyer-ai.spec", env=env)
    print(f"Standalone distribution: {output / 'lawyer-ai'}")


if __name__ == "__main__":
    main()
