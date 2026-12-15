# Build and release standalone executables

The workflow builds native x64 PyInstaller distributions on Ubuntu 22.04 and Windows. CPU and CUDA builds share the same application and specification. CPU uses the PyTorch 2.15.0 CPU wheel. CUDA uses PyTorch 2.15.0 with CUDA 13.2. Both platforms use CPython 3.12.16. The Windows workflow obtains that patch through uv because the GitHub setup-python manifest does not provide a native Windows installer for it.

The frontend consists of checked-in HTML, CSS, and JavaScript. The build stages those three files under `build/pyinstaller/frontend-dist` and includes them as `app/static` in the bundle. Node is unnecessary.

## Build locally

Use native x64 Python 3.12 on the target OS. For parity with the release matrix, use Python 3.12.16 and Ubuntu 22.04 for Linux. A WSL 2 Ubuntu 22.04 distribution works for the Linux build. Install `binutils` and `libquadmath0` for PyInstaller's Linux library analysis. Windows builds need native Windows Python.

```bash
scripts/build_linux.sh --variant cpu
python3.12 scripts/release_assets.py --variant cpu --version 0.1.0rc3
```

```powershell
.\scripts\build_windows.ps1 --variant cpu
py -3.12 scripts/release_assets.py --variant cpu --version 0.1.0rc3
```

The wrappers accept `PYTHON` to select an interpreter and forward arguments to [build.py](../scripts/build.py). The build clears only its dedicated `build/pyinstaller/` and `dist/pyinstaller/` directories. This preserves other build outputs in the checkout. Executables and their bundled files are in `dist/pyinstaller/lawyer-ai/`. The release helper verifies the version, runs offline CPU inference and HTTP smoke tests, and writes archives, numbered parts if needed, and checksums under `dist/pyinstaller/release-assets/`.

To build Linux from another WSL 2 distribution, use the Jammy builder. The base image and Python runtime must be downloaded when absent.

```bash
docker build --file Dockerfile.build --tag lawyer-ai-build:jammy .
docker run --rm --user "$(id -u):$(id -g)" --env HOME=/tmp \
  --volume "$PWD:/src" lawyer-ai-build:jammy --variant cpu
```

The CPU and CUDA builds use one-directory mode with UPX disabled. A CPU-only one-file build is possible by adapting the spec to put binaries and data into `EXE` and dropping `COLLECT`. It self-extracts at each launch. Keep CUDA in one-directory mode. Windows builds show a console by default. Use `--windowed` only for desktop use where console logs are unnecessary. The repository provides no Windows icon file. Windows builds include product and file version metadata.

## Validate GitHub Actions before releasing

The workflow must exist on the repository's default branch for manual dispatch. Push the branch you want GitHub to build, then select it when starting the workflow. Manual runs upload artifacts and skip publishing.

```bash
git push -u origin packaging/pyinstaller
gh workflow run release.yml --ref packaging/pyinstaller
gh run list --workflow release.yml --branch packaging/pyinstaller
gh run watch <run-id> --exit-status
gh run download <run-id> --dir release-check
```

If GitHub cannot find the workflow, first merge the workflow into the repository's default branch. Then dispatch the desired branch or run **Standalone release** from the Actions tab. Download the artifact for the platform and variant you want to check.

## Cut a release

1. Update `version` in [pyproject.toml](../pyproject.toml) and update the release documentation if needed. Use `1.0.0rc1` in Python package metadata for a Git tag such as `v1.0.0-rc1`. The workflow embeds the tag version without its leading `v` in the binaries and asset names.
2. Commit the version changes and run a successful manual workflow on the commit you intend to tag.
3. Tag that commit and push the tag.

   ```bash
   git tag v1.0.0
   git push origin v1.0.0
   gh run list --workflow release.yml --branch v1.0.0
   gh run watch <run-id> --exit-status
   gh release view v1.0.0
   ```

The release job runs only after all four tag builds pass. It checks each SHA-256 and the completeness of any split archive before publishing. It adds generated release notes and the exact reassembly command for each split asset. Tags with `-rc`, `-beta`, or `-alpha` publish as pre-releases. GitHub requires release assets below 2 GiB per file. The workflow splits larger archives at 1,900 MiB and checks each output against that threshold. CUDA builds need several gigabytes for dependencies, build files, and archives even when the final release files are split.

## Diagnose a failed build

- Rebuild with `scripts/build_linux.sh --variant cpu --log-level DEBUG` or pass the equivalent flags to the Windows wrapper. Inspect the console and `build/pyinstaller/pyinstaller/**/warn-*.txt`. Failed CI jobs upload the warning files when available.
- Use the bundled executable’s `--selftest --device cpu` to isolate startup, static resources, and Transformers imports. It uses an isolated temporary workspace and a tiny randomly initialized model, with no model download.
- If a lazy module or native library is missing, add the specific import, metadata, or library to [the spec](../packaging/lawyer-ai.spec). Rebuild and retest an extracted archive outside the checkout.
- Use an up-to-date NVIDIA driver for an actual CUDA test. CI's CPU and automatic fallback checks cannot establish that device inference works on an NVIDIA host.
- If compiling the CUDA variant exceeds runner storage, inspect the available space before reducing the dependency set or selecting a larger runner.

User-facing installation, checksums, and archive commands are in the [README](../README.md#standalone-downloads).
