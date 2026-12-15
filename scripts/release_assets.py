"""Smoke-test, archive, and checksum native standalone builds."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PART_LIMIT = 1900 * 1024 * 1024


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def split_archive(archive: Path, limit: int = PART_LIMIT) -> list[Path]:
    if archive.stat().st_size <= limit:
        return [archive]
    remaining = archive.stat().st_size
    parts = []
    with archive.open("rb") as source:
        while remaining:
            part = archive.with_name(f"{archive.name}.part{len(parts) + 1:03d}")
            with part.open("wb") as target:
                size = min(remaining, limit)
                pending = size
                while pending:
                    block = source.read(min(pending, 8 * 1024 * 1024))
                    if not block:
                        raise OSError(f"Unexpected EOF while splitting {archive.name}")
                    target.write(block)
                    pending -= len(block)
            remaining -= size
            parts.append(part)
    archive.unlink()
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--discard-build-env", action="store_true", help="Free CI disk after the smoke tests")
    args = parser.parse_args()

    dist = ROOT / "dist" / "pyinstaller"
    bundle = dist / "lawyer-ai"
    windows = sys.platform == "win32"
    executable = bundle / ("lawyer-ai.exe" if windows else "lawyer-ai")
    version = subprocess.check_output([str(executable), "--version"], text=True, timeout=60)
    if version.strip() != f"Lawyer AI {args.version}":
        raise RuntimeError(f"Unexpected executable version: {version.strip()!r}")
    subprocess.run([str(executable), "--selftest", "--device", "cpu"], check=True, timeout=240)
    if args.variant == "cuda":
        # Standard hosted runners have no GPU. Exercise automatic fallback separately.
        subprocess.run([str(executable), "--selftest", "--device", "auto"], check=True, timeout=240)
    if args.discard_build_env:
        shutil.rmtree(ROOT / "build" / "pyinstaller" / "venv")

    output = dist / "release-assets"
    output.mkdir(exist_ok=False)
    platform = "windows" if windows else "linux"
    archive = output / f"lawyer-ai-v{args.version}-{platform}-x64-{args.variant}.{('zip' if windows else 'tar.gz')}"
    if windows:
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as compressed:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    compressed.write(path, path.relative_to(dist))
    else:
        if not executable.stat().st_mode & 0o111:
            raise RuntimeError("Linux executable is missing execute permission")
        with tarfile.open(archive, "w:gz", compresslevel=6) as compressed:
            compressed.add(bundle, arcname="lawyer-ai")

    print(f"{archive.name}: {archive.stat().st_size:,} bytes")
    assets = split_archive(archive)
    (output / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in assets), encoding="ascii",
    )
    for asset in assets:
        if asset.stat().st_size > PART_LIMIT:
            raise RuntimeError(f"Release asset still exceeds the split threshold: {asset.name}")
        print(f"Release asset: {asset.name} ({asset.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
