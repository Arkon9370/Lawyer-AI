"""Background training jobs and durable adapter metadata."""
from __future__ import annotations

import json
import logging
import secrets
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import time
from typing import Literal

from pydantic import BaseModel, Field

from training.finetune import TrainingCancelled, train_adapter
from training.library import IDENTIFIER, DatasetLibrary

logger = logging.getLogger(__name__)
FINAL_PHASES = {"completed", "failed", "cancelled", "interrupted"}


class JobRequest(BaseModel):
    dataset: str = Field(max_length=32)
    model: str = Field(max_length=60)
    device: Literal["auto", "cpu"] = "auto"
    epochs: int = Field(default=1, ge=1, le=5)
    max_steps: int = Field(default=24, ge=1, le=2500)
    sequence_length: int = Field(default=256, ge=64, le=512)
    learning_rate: float = Field(default=0.0002, ge=0.000001, le=0.01)


def runtime_available() -> bool:
    return all(find_spec(package) is not None for package in ("torch", "transformers", "peft", "accelerate"))


class TrainingJobs:
    def __init__(self, root: Path, datasets: DatasetLibrary, compute_lock: Lock):
        self.root = root
        self.datasets = datasets
        self.compute_lock = compute_lock
        self.lock = Lock()
        self.active: tuple[str, str, Event] | None = None

    def _read(self, path: Path):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["phase"] not in FINAL_PHASES and (not self.active or self.active[1] != record["id"]):
            record["phase"] = "interrupted"
        return record

    def list(self, profile: str) -> list[dict]:
        with self.lock:
            jobs = [self._read(path) for path in (self.root / profile).glob("*/job.json")]
        return sorted(jobs, key=lambda row: row["created"], reverse=True)

    def adapter(self, profile: str, identifier: str) -> tuple[dict, Path]:
        if not IDENTIFIER.fullmatch(identifier):
            raise ValueError("Adapter not found in this profile.")
        folder = self.root / profile / identifier
        with self.lock:
            if not (folder / "job.json").is_file():
                raise ValueError("Adapter not found in this profile.")
            record = self._read(folder / "job.json")
        adapter = folder / "adapter"
        if record["phase"] != "completed" or not (adapter / "adapter_model.safetensors").is_file():
            raise ValueError("This adapter is not ready.")
        return record, adapter

    def start(self, profile: str, job: JobRequest, base: Path, base_revision: str) -> dict:
        if not runtime_available():
            raise ValueError("Install the optional training dependencies and restart the app.")
        dataset, rows = self.datasets.load(profile, job.dataset)
        with self.lock:
            if self.active:
                raise ValueError("A training job is already running on this device.")
            identifier = secrets.token_hex(16)
            folder = self.root / profile / identifier
            folder.mkdir(parents=True)
            record = {"id": identifier, "created": time(), "phase": "queued", "step": 0,
                      "dataset": dataset, "options": job.model_dump(), "base_revision": base_revision}
            self._write(folder, record)
            event = Event()
            self.active = (profile, identifier, event)
            Thread(target=self._run, args=(folder, record, job, base, rows, event), daemon=True).start()
            return record.copy()

    def cancel(self, profile: str, identifier: str):
        with self.lock:
            if not self.active or self.active[:2] != (profile, identifier):
                raise ValueError("This training job is not running in your profile.")
            self.active[2].set()

    @staticmethod
    def _write(folder: Path, record: dict):
        temporary = folder / "job.tmp"
        temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        temporary.replace(folder / "job.json")

    def _run(self, folder, record, options, base, rows, event):
        def update(**changes):
            with self.lock:
                record.update(changes)
                self._write(folder, record)

        try:
            while not self.compute_lock.acquire(timeout=0.2):
                if event.is_set():
                    raise TrainingCancelled
            try:
                if event.is_set():
                    raise TrainingCancelled
                with TemporaryDirectory(dir=folder) as temporary:
                    staging = Path(temporary) / "adapter"
                    metrics = train_adapter(str(base), rows, staging, options, event, update)
                    if event.is_set():
                        raise TrainingCancelled
                    staging.rename(folder / "adapter")
                update(phase="completed", metrics=metrics)
            finally:
                self.compute_lock.release()
        except TrainingCancelled:
            update(phase="cancelled")
        except (ValueError, OSError) as exc:
            logger.exception("Training job %s failed", record["id"])
            update(phase="failed", error=str(exc) if isinstance(exc, ValueError) else "Could not read or save the local training files.")
        except Exception:
            logger.exception("Training job %s failed", record["id"])
            update(phase="failed", error="Training failed. Check the runtime or available VRAM and try CPU or a smaller model.")
        finally:
            with self.lock:
                self.active = None
