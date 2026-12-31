"""Pinned local model catalog and machine fit estimates."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from threading import Lock, Thread

import psutil
from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
from huggingface_hub.constants import HF_HUB_CACHE

from core.config import ModelConfig, workspace_dir
from core.resources import resource_path

logger = logging.getLogger(__name__)
MIB = 1024 ** 2
GIB = 1024 ** 3
COMMON_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "README.md")


@dataclass(frozen=True)
class CatalogModel:
    id: str
    label: str
    parameters: str
    repo: str
    revision: str
    weights_bytes: int
    shards: int = 1
    gguf: str | None = None  # a single GGUF file, saved in the models folder

    @property
    def weights(self) -> tuple[str, ...]:
        if self.gguf:
            return (self.gguf,)
        if self.shards == 1:
            return ("model.safetensors",)
        return tuple(f"model-{index:05d}-of-{self.shards:05d}.safetensors" for index in range(1, self.shards + 1))

    @property
    def runtime_files(self) -> tuple[str, ...]:
        if self.gguf:
            return self.weights
        index = ("model.safetensors.index.json",) if self.shards > 1 else ()
        return ("config.json", "tokenizer.json", "tokenizer_config.json", *index, *self.weights)


CATALOG = {
    model.id: model for model in (
        CatalogModel("qwen3-4b", "Qwen3 4B (recommended)", "4B", "Qwen/Qwen3-4B-GGUF",
                     "bc640142c66e1fdd12af0bd68f40445458f3869b", 2497280256, gguf="Qwen3-4B-Q4_K_M.gguf"),
        CatalogModel("smollm2-135m", "SmolLM2 135M Instruct", "135M", "HuggingFaceTB/SmolLM2-135M-Instruct",
                     "12fd25f77366fa6b3b4b768ec3050bf629380bac", 269060552),
        CatalogModel("smollm2-360m", "SmolLM2 360M Instruct", "360M", "HuggingFaceTB/SmolLM2-360M-Instruct",
                     "a10cc1512eabd3dde888204e902eca88bddb4951", 723674912),
        CatalogModel("qwen-05b", "Qwen2.5 0.5B Instruct", "0.5B", "Qwen/Qwen2.5-0.5B-Instruct",
                     "7ae557604adf67be50417f59c2c2f167def9a775", 988097824),
        CatalogModel("qwen-15b", "Qwen2.5 1.5B Instruct", "1.5B", "Qwen/Qwen2.5-1.5B-Instruct",
                     "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", 3087467144),
        CatalogModel("smollm2-17b", "SmolLM2 1.7B Instruct", "1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                     "31b70e2e869a7173562077fd711b654946d38674", 3422777952),
        CatalogModel("smollm3-3b", "SmolLM3 3B", "3B", "HuggingFaceTB/SmolLM3-3B",
                     "a07cc9a04f16550a088caea529712d1d335b0ac1", 6150235008, 2),
        CatalogModel("qwen-7b", "Qwen2.5 7B Instruct", "7B", "Qwen/Qwen2.5-7B-Instruct",
                     "a09a35458c702b33eeacc393d103063234e8bc28", 15231291208, 4),
    )
}
TRAINING_MODELS = ("smollm2-135m", "smollm2-360m", "qwen-05b")
# Models under about 3B misread statutes in testing. File sizes of a 3B model, a little rounded down.
SMALL_GGUF, SMALL_SAFETENSORS = int(1.6 * GIB), int(4.5 * GIB)


def explains_law(weights_bytes: int, *, gguf: bool) -> bool:
    return weights_bytes >= (SMALL_GGUF if gguf else SMALL_SAFETENSORS)


class ModelCatalogError(Exception):
    pass


def hardware_profile(cache_dir: Path, desktop_device: str | None = None) -> dict:
    memory = psutil.virtual_memory()
    storage = cache_dir
    while not storage.exists() and storage.parent != storage:
        storage = storage.parent
    gpus = []
    if desktop_device == "cuda":
        import torch

        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            gpus.append({"name": torch.cuda.get_device_name(index), "total": total, "free": free})
    elif desktop_device != "cpu":
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=True,
            ).stdout
            for row in output.splitlines():
                name, total, free = row.rsplit(",", 2)
                gpus.append({"name": name.strip(), "total": int(total) * MIB, "free": int(free) * MIB})
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    gguf_available = find_spec("llama_cpp") is not None
    gguf_gpu = False
    if gguf_available and gpus:
        try:
            from models.loader import import_llama_cpp

            gguf_gpu = bool(import_llama_cpp().llama_supports_gpu_offload())
        except (ImportError, OSError, RuntimeError):
            gguf_available = False
    return {
        "platform": platform.system(), "architecture": platform.machine(),
        "cpu_count": psutil.cpu_count(logical=True),
        "ram_total": memory.total, "ram_available": memory.available,
        "disk_free": shutil.disk_usage(storage).free, "gpus": gpus,
        "apple_silicon": platform.system() == "Darwin" and platform.machine() == "arm64",
        "transformers": find_spec("torch") is not None and find_spec("transformers") is not None,
        "gguf": gguf_available,
        "gguf_gpu": gguf_gpu,
    }


def estimate_fit(weights_bytes: int, hardware: dict, *, gguf: bool = False) -> tuple[str | None, str]:
    ram = hardware["ram_available"]
    if gguf:
        if not hardware["gguf"]:
            return None, "Install llama-cpp-python for GGUF files."
        gpu = hardware["gpus"][0] if hardware["gpus"] else None
        if hardware.get("gguf_gpu") and gpu and gpu["free"] >= weights_bytes * 1.10 + 512 * MIB and ram >= 512 * MIB:
            return "cuda", "Estimated to fit with GGUF layers offloaded to NVIDIA GPU."
        if ram >= weights_bytes + 768 * MIB:
            return "cpu", "Estimated to fit in available system RAM."
        return None, "Estimated RAM or compatible GPU memory is insufficient for this GGUF."
    if not hardware["transformers"]:
        return None, "Install PyTorch and Transformers to run this model."
    gpu = hardware["gpus"][0] if hardware["gpus"] else None
    # The full-precision loader stages checkpoint tensors in system memory.
    if gpu and gpu["free"] >= weights_bytes * 1.2 + 384 * MIB and ram >= weights_bytes + 384 * MIB:
        return "cuda", "Estimated to fit in available NVIDIA VRAM and system RAM."
    if hardware["apple_silicon"] and ram >= weights_bytes * 1.25 + 768 * MIB:
        return "mps", "Estimated to fit in Apple Silicon unified memory."
    if ram >= weights_bytes * 2.15 + 768 * MIB:
        return "cpu", "Estimated to fit in available system RAM using CPU."
    return None, "Estimated RAM or VRAM is insufficient at this precision."


def possible_device(weights_bytes: int, hardware: dict, *, gguf: bool = False) -> str | None:
    total = {
        **hardware,
        "ram_available": hardware["ram_total"] * 0.85,
        "gpus": [{**gpu, "free": gpu["total"]} for gpu in hardware["gpus"]],
    }
    return estimate_fit(weights_bytes, total, gguf=gguf)[0]


def transformers_file_size(directory: Path) -> int:
    """Check a local safetensors directory and return the combined weight size."""
    if not all((directory / filename).is_file() for filename in ("config.json", "tokenizer_config.json")):
        return 0
    single = directory / "model.safetensors"
    if single.is_file():
        return single.stat().st_size
    index = directory / "model.safetensors.index.json"
    if not index.is_file() or index.stat().st_size > 4 * MIB:
        return 0
    metadata = json.loads(index.read_text(encoding="utf-8"))
    weight_map = metadata.get("weight_map") if isinstance(metadata, dict) else None
    if not isinstance(weight_map, dict):
        return 0
    weights = set(weight_map.values())
    if not weights or any(
        not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors")
        or not (directory / name).is_file() for name in weights
    ):
        return 0
    return sum((directory / name).stat().st_size for name in weights)


class ModelCatalog:
    def __init__(self, configured: ModelConfig | None, *, cache_dir=None, import_dir=None, desktop_device=None):
        self.configured = configured
        self.desktop_device = desktop_device
        self.cache_dir = Path(cache_dir or HF_HUB_CACHE).expanduser()
        self.import_dir = Path(import_dir or workspace_dir() / "models_store")
        self.lock = Lock()
        self.jobs: dict[str, dict] = {}

    def _hardware(self) -> dict:
        if self.desktop_device is None:
            return hardware_profile(self.cache_dir)
        return hardware_profile(self.cache_dir, self.desktop_device)

    def _snapshot(self, model: CatalogModel) -> Path:
        if model.gguf:
            return self.import_dir
        return self.cache_dir / f"models--{model.repo.replace('/', '--')}" / "snapshots" / model.revision

    def _installed(self, model: CatalogModel, *, allow_in_progress: bool = False) -> bool:
        if self.desktop_device and not allow_in_progress and self.jobs.get(model.id, {}).get("state") == "running":
            return False
        folder = self._snapshot(model)
        try:
            return all((folder / name).is_file() for name in model.runtime_files) and sum(
                (folder / name).stat().st_size for name in model.weights
            ) == model.weights_bytes
        except OSError:
            return False

    def training_base(self, identifier: str) -> Path:
        if identifier not in TRAINING_MODELS:
            raise ModelCatalogError("Choose a supported small instruction model for training.")
        model = CATALOG[identifier]
        if self._installed(model):
            return self._snapshot(model)
        bundled = self.import_dir / "checkpoints" / model.repo / model.revision
        if all((bundled / name).is_file() for name in model.runtime_files) and sum(
            (bundled / name).stat().st_size for name in model.weights
        ) == model.weights_bytes:
            return bundled
        raise ModelCatalogError("Download this base model in Models before training.")

    def training_options(self) -> list[dict]:
        options = []
        for identifier in TRAINING_MODELS:
            try:
                self.training_base(identifier)
                installed = True
            except ModelCatalogError:
                installed = False
            options.append({"id": identifier, "label": CATALOG[identifier].label, "installed": installed})
        return options

    def _imports(self):
        if not self.import_dir.is_dir():
            return
        try:
            candidates = sorted(self.import_dir.iterdir())
        except OSError:
            return
        for candidate in candidates:
            try:
                if candidate.is_symlink():
                    continue
                gguf = candidate.is_file() and candidate.suffix.lower() == ".gguf"
                size = candidate.stat().st_size if gguf else transformers_file_size(candidate) if candidate.is_dir() else 0
                if size:
                    identifier = "import-" + hashlib.sha256(candidate.name.encode()).hexdigest()[:16]
                    yield identifier, candidate, size, gguf
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def inventory(self) -> dict:
        hardware = self._hardware()
        with self.lock:
            jobs = {key: value.copy() for key, value in self.jobs.items()}
        models = []
        if self.configured is not None:
            configured_path = Path(self.configured.gguf_path or self.configured.base_model)
            models.append({
                "id": "configured", "label": configured_path.name, "kind": "configured",
                "installed": True, "usable": True, "device": self.configured.device,
                "fit": "Use the runtime settings from the server configuration.",
            })
        for model in CATALOG.values():
            installed = self._installed(model)
            if model.gguf and (self.import_dir / model.gguf).is_file():
                continue  # listed below with the other files in the models folder
            device, fit = estimate_fit(model.weights_bytes, hardware, gguf=bool(model.gguf))
            # A previously loaded model can consume free memory. Installed models stay selectable
            # when they fit total hardware and the server can release its previous model first.
            possible = possible_device(model.weights_bytes, hardware, gguf=bool(model.gguf))
            job = jobs.get(model.id)
            disk_ok = hardware["disk_free"] >= model.weights_bytes + 64 * MIB
            models.append({
                "id": model.id, "label": model.label, "kind": "catalog", "parameters": model.parameters,
                "license": "Apache-2.0", "url": f"https://huggingface.co/{model.repo}/tree/{model.revision}",
                "bytes": model.weights_bytes, "installed": installed,
                "usable": bool(device or (installed and possible)), "device": device or possible,
                "fit": fit if device or not possible else "May fit once other applications or models release memory.",
                "downloadable": disk_ok and bool(device or possible),
                "download_issue": "" if disk_ok else "Not enough free disk space for this download.",
                "job": job,
            })
        for identifier, path, size, gguf in self._imports():
            device, fit = estimate_fit(size, hardware, gguf=gguf)
            possible = possible_device(size, hardware, gguf=gguf)
            models.append({
                "id": identifier, "label": path.name, "kind": "imported", "bytes": size,
                "license": "User-supplied file", "installed": True, "usable": bool(device or possible), "fits_now": bool(device),
                "device": device or possible,
                "fit": fit if device or not possible else "May fit once other applications or models release memory.",
            })
        preferred = next((model["id"] for model in models
                          if model["kind"] == "imported" and model["usable"] and model["fits_now"]
                          and model["label"].casefold() == "qwen3-4b-q4_k_m.gguf"), None)
        return {"hardware": hardware, "models": models, "models_dir": str(self.import_dir),
                "preferred_model": preferred}

    def explains_law(self, identifier: str) -> bool:
        """Whether a model is large enough to put the law in its own words. Trained adapters sit on small models."""
        if identifier == "configured" and self.configured is not None:
            return self.configured.explains_law
        if identifier in CATALOG:
            return bool(CATALOG[identifier].gguf) or explains_law(CATALOG[identifier].weights_bytes, gguf=False)
        return any(identifier == imported and explains_law(size, gguf=gguf) for imported, _, size, gguf in self._imports())

    def config_for(self, identifier: str) -> ModelConfig:
        if identifier == "configured" and self.configured is not None:
            return self.configured
        model = CATALOG.get(identifier)
        if model and not model.gguf:
            if not self._installed(model):
                raise ModelCatalogError("Download this model before selecting it.")
            device, fit = estimate_fit(model.weights_bytes, self._hardware())
            if device is None:
                raise ModelCatalogError(fit)
            return ModelConfig(base_model=str(self._snapshot(model)), adapter_dir="", device=device)
        for imported_id, path, size, gguf in self._imports():
            if identifier == imported_id:
                device, fit = estimate_fit(size, self._hardware(), gguf=gguf)
                if device is None:
                    raise ModelCatalogError(fit)
                return ModelConfig(base_model=str(path), gguf_path=str(path) if gguf else None,
                                   adapter_dir="", device=device)
        raise ModelCatalogError("Choose an installed local model from the catalog.")

    def start_download(self, identifier: str) -> dict:
        model = CATALOG.get(identifier)
        if model is None:
            raise ModelCatalogError("This model is not in the download catalog.")
        if self._installed(model):
            return {"state": "complete", "message": "Already downloaded."}
        hardware = self._hardware()
        if hardware["disk_free"] < model.weights_bytes + 64 * MIB:
            raise ModelCatalogError("Free disk space before downloading this model.")
        if possible_device(model.weights_bytes, hardware, gguf=bool(model.gguf)) is None:
            raise ModelCatalogError("This checkpoint does not fit the detected hardware and runtime.")
        with self.lock:
            for other, job in self.jobs.items():
                if job["state"] == "running":
                    if other == identifier:
                        return job.copy()
                    raise ModelCatalogError("Wait for the current model download to finish.")
            job = {"state": "running", "done": 0, "total": 0, "message": "Preparing download"}
            self.jobs[identifier] = job
            Thread(target=self._download, args=(model,), daemon=True).start()
            return job.copy()

    def _download(self, model: CatalogModel):
        files = model.weights if model.gguf else tuple(dict.fromkeys((*COMMON_FILES, *model.runtime_files,
                                     *(("LICENSE",) if model.repo.startswith("Qwen/") else ()))))
        try:
            for count, name in enumerate(files, 1):
                with self.lock:
                    self.jobs[model.id] = {"state": "running", "done": count - 1, "total": len(files),
                                           "message": f"Fetching {name}"}
                logger.info("Downloading %s (%d/%d): %s", model.label, count, len(files), name)
                target = {"local_dir": self.import_dir} if model.gguf else {"cache_dir": self.cache_dir}
                path = Path(hf_hub_download(model.repo, name, revision=model.revision, token=False, **target))
                if (self.desktop_device or model.gguf) and name in model.weights:
                    self._verify_weight(model, name, path)
            if not self._installed(model, allow_in_progress=True):
                raise ModelCatalogError("The cached weights did not match the pinned checkpoint.")
        except Exception as exc:
            logger.exception("Model download failed for %s", model.id)
            message = "Download failed. Check the connection and disk space, then retry."
            if self.desktop_device:
                if isinstance(exc, ModelCatalogError):
                    message = str(exc)
                elif os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}:
                    message = "Offline mode requires cached weights or a local checkpoint in the models directory."
            result = {"state": "failed", "message": message}
        else:
            result = {"state": "complete", "message": "Ready to use locally.", "done": len(files), "total": len(files)}
        with self.lock:
            self.jobs[model.id] = result

    def _verify_weight(self, model: CatalogModel, name: str, path: Path) -> None:
        manifest = resource_path("data", "model_snapshots.json")
        entries = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
        expected = next(
            (file["sha256"] for entry in entries
             if entry["repository"] == model.repo and entry["revision"] == model.revision
             for file in entry["files"] if file["name"] == name),
            None,
        )
        if expected is None:
            # The pinned Hub revision provides SHA-256 ETags for large weight blobs.
            expected = get_hf_file_metadata(hf_hub_url(model.repo, name, revision=model.revision), token=False).etag
        if not expected or len(expected) != 64:
            raise ModelCatalogError("The checkpoint has no downloadable SHA-256 checksum.")
        with path.open("rb") as weight:
            actual = hashlib.file_digest(weight, "sha256").hexdigest()
        if actual != expected:
            # Remove the failed cache entry so the next download can fetch it again.
            blob = path.resolve()
            path.unlink(missing_ok=True)
            if blob != path and blob.parent.name == "blobs" and blob.is_relative_to(self.cache_dir.resolve()):
                blob.unlink(missing_ok=True)
            raise ModelCatalogError("The downloaded weights failed SHA-256 verification. Retry the download.")
