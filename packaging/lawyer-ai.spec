# -*- mode: python ; coding: utf-8 -*-
"""Native, onedir build for the installed Torch variant."""
import os
from pathlib import Path
import re
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
work = Path(os.environ["LAWYER_PACKAGING_BUILD"])
variant = os.environ["LAWYER_PACKAGING_VARIANT"]

datas = [(str(work / "frontend-dist"), "app/static"),
         (str(work / "packaged-version.txt"), "."),
         (str(root / "data" / "model_snapshots.json"), "data")]
binaries = []
for module in ("pypdfium2_raw", "onnxruntime"):
    datas += collect_data_files(module)
    binaries += collect_dynamic_libs(module)
for dist in ("torch", "transformers", "tokenizers", "safetensors", "accelerate", "huggingface-hub",
             "sentence-transformers", "peft", "numpy", "onnxruntime", "pypdfium2", "python-multipart", "kernels"):
    datas += copy_metadata(dist)
datas += collect_data_files("transformers", includes=["**/*.jinja"])
datas += collect_data_files("sentence_transformers", includes=["**/*.json"])
# Transformers imports kernels even on CPU, and kernels reads this manifest at import time.
datas += collect_data_files("kernels", includes=["_internals/python_depends.json"])

hidden = [
    "uvicorn.logging", "uvicorn.loops.auto", "uvicorn.loops.asyncio", "uvicorn.lifespan.on", "uvicorn.lifespan.off",
    "uvicorn.protocols.http.auto", "uvicorn.protocols.http.h11_impl", "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.wsproto_impl", "transformers.generation", "transformers.integrations.sdpa_attention",
    "python_multipart", "multipart", "huggingface_hub.utils._runtime", "onnxruntime.capi._pybind_state",
    "email.mime.text", "email.mime.multipart",
]
# Transformers resolves AutoModel classes lazily. Keep the catalog and embedding
# architectures plus the text models used by the existing adapter workflow.
for architecture in ("auto", "llama", "qwen2", "smollm3", "bert", "distilbert", "mistral", "qwen3"):
    hidden += collect_submodules("transformers.models." + architecture)
if variant == "cuda":
    datas += copy_metadata("bitsandbytes")
    binaries += collect_dynamic_libs("bitsandbytes")
    hidden += ["bitsandbytes", "transformers.integrations.bitsandbytes"]
    if sys.platform == "linux":
        # Linux CUDA wheels install shared libraries in a namespace package.
        binaries += collect_dynamic_libs("nvidia", search_patterns=["*.so*"])

version_info = None
if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
    )
    release = (work / "packaged-version.txt").read_text(encoding="utf-8").strip()
    numeric = tuple(map(int, re.match(r"^(\d+)\.(\d+)\.(\d+)", release).groups())) + (0,)
    version_info = VSVersionInfo(
        ffi=FixedFileInfo(filevers=numeric, prodvers=numeric, mask=0x3f, flags=0,
                          OS=0x40004, fileType=1, subtype=0, date=(0, 0)),
        kids=[StringFileInfo([StringTable("040904B0", [
            StringStruct("FileDescription", "Lawyer AI"),
            StringStruct("ProductName", "Lawyer AI"),
            StringStruct("OriginalFilename", "lawyer-ai.exe"),
            StringStruct("FileVersion", release),
            StringStruct("ProductVersion", release),
        ])]), VarFileInfo([VarStruct("Translation", [1033, 1200])])],
    )

analysis = Analysis(
    [str(root / "app" / "desktop.py")], pathex=[str(root)],
    binaries=binaries, datas=datas, hiddenimports=hidden,
    excludes=["pytest", "IPython", "notebook", "matplotlib", "tkinter", "torchvision", "torchaudio", "tensorflow"],
    # The Transformers lazy importer discovers its public classes from Python source.
    module_collection_mode={"transformers": "pyz+py"},
)
archive = PYZ(analysis.pure)
exe = EXE(
    archive, analysis.scripts, [], exclude_binaries=True, name="lawyer-ai",
    upx=False, console=os.environ.get("LAWYER_PACKAGING_WINDOWED") != "1",
    version=version_info,
)
distribution = COLLECT(exe, analysis.binaries, analysis.datas, name="lawyer-ai", upx=False)
