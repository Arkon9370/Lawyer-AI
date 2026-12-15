"""Validate four CI artifact sets and prepare GitHub release notes and checksums."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil

from release_assets import PART_LIMIT, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("downloads", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+(?:-[0-9A-Za-z][0-9A-Za-z.-]*)?", args.tag):
        parser.error("Expected a version tag such as v1.0.0 or v1.0.0-rc1")
    args.output.mkdir(exist_ok=False)
    checksums = []
    split = {}
    for os_name, suffix in (("windows", "zip"), ("linux", "tar.gz")):
        for variant in ("cpu", "cuda"):
            base = f"lawyer-ai-{args.tag}-{os_name}-x64-{variant}.{suffix}"
            source = args.downloads / f"lawyer-ai-{os_name}-{variant}"
            entries = {}
            for line in (source / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
                digest, separator, name = line.partition("  ")
                allowed = re.fullmatch(re.escape(base) + r"(?:\.part\d{3})?", name)
                if not (separator and allowed and re.fullmatch(r"[0-9a-f]{64}", digest) and name not in entries):
                    raise ValueError(f"Invalid checksum entry for {base}: {line!r}")
                entries[name] = digest
            names = sorted(entries)
            if names != [base]:
                if not names or names != [f"{base}.part{i:03d}" for i in range(1, len(names) + 1)]:
                    raise ValueError(f"Missing or invalid archive parts for {base}")
                split[base] = os_name
            for name in names:
                path = source / name
                if path.stat().st_size > PART_LIMIT or sha256(path) != entries[name]:
                    raise ValueError(f"Size or checksum mismatch: {name}")
                # The downloaded assets and release directory are on the same runner disk.
                shutil.move(path, args.output / name)
                checksums.append(f"{entries[name]}  {name}\n")
    (args.output / "SHA256SUMS.txt").write_text("".join(checksums), encoding="ascii")

    notes = [
        "Download the CPU build for your platform unless you want NVIDIA CUDA acceleration.",
        "Verify the downloaded files against `SHA256SUMS.txt`, extract the complete directory, and run `lawyer-ai` or `lawyer-ai.exe`.",
    ]
    for base, os_name in split.items():
        if os_name == "linux":
            command = f"cat {base}.part[0-9][0-9][0-9] > {base}\ntar -xzf {base}"
            language = "bash"
        else:
            command = (
                f"$archive = '{base}'\n"
                "$out = [IO.File]::Create((Join-Path (Get-Location) $archive))\n"
                "try {\n"
                '  Get-ChildItem -File "$archive.part???" | Sort-Object Name | ForEach-Object {\n'
                "    $part = $_.OpenRead()\n    try { $part.CopyTo($out) } finally { $part.Dispose() }\n"
                "  }\n} finally { $out.Dispose() }\n"
                "tar.exe -xf $archive"
            )
            language = "powershell"
        notes += ["", f"### Reassemble `{base}`", "", f"```{language}", command, "```"]
    (args.output.parent / "release-notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
