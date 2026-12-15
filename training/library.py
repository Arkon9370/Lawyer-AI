"""Profile-scoped dataset imports and public Hugging Face discovery."""
from __future__ import annotations

import json
import re
import secrets
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import validate_repo_id

from training.data import MAX_BYTES, T01_REPO, load_examples, practice_examples

IDENTIFIER = re.compile(r"^[a-f0-9]{32}$")
PRACTICE = {"id": "practice", "title": "Contract clause practice", "origin": "Built-in synthetic examples",
            "status": "ready", "rows": 32, "license": "Project-authored practice data"}
T01 = {"id": "t01", "title": "MIKE Indian Legal Triage", "origin": "Indian legal training dataset",
       "status": "hold", "rows": 10913, "license": "CC BY 4.0", "url": "https://huggingface.co/datasets/itsalloverig/MIKE-dataset"}


class DatasetLibrary:
    def __init__(self, root: Path):
        self.root = root

    def _directory(self, profile: str) -> Path:
        return self.root / profile / "datasets"

    def search(self, profile: str, query: str) -> list[dict]:
        records = [PRACTICE, T01]
        for path in self._directory(profile).glob("*/dataset.json"):
            records.append(json.loads(path.read_text(encoding="utf-8")))
        terms = query.casefold().split()
        return [row for row in records if all(term in " ".join(
            str(row.get(field, "")) for field in ("id", "title", "origin", "license")
        ).casefold() for term in terms)]

    def save(self, profile: str, source: Path, title: str, origin: str, *, license_name: str = "", url: str = "", revision: str = ""):
        rows, sha256 = load_examples(source)
        root = self._directory(profile)
        root.mkdir(parents=True, exist_ok=True)
        identifier = secrets.token_hex(16)
        item = {"id": identifier, "title": title, "origin": origin, "status": "ready",
                "rows": len(rows), "sha256": sha256, "license": license_name, "url": url, "revision": revision}
        with TemporaryDirectory(dir=root) as temporary:
            staging = Path(temporary) / "dataset"
            staging.mkdir()
            shutil.copyfile(source, staging / "rows.jsonl")
            (staging / "dataset.json").write_text(json.dumps(item), encoding="utf-8")
            staging.rename(root / identifier)
        return item

    def load(self, profile: str, identifier: str):
        if identifier == "practice":
            return PRACTICE, practice_examples()
        if identifier == "t01":
            raise ValueError("MIKE (T01) is on hold and has zero approved training rows.")
        if not IDENTIFIER.fullmatch(identifier):
            raise ValueError("Choose a dataset from your training library.")
        directory = self._directory(profile) / identifier
        if not (directory / "dataset.json").is_file():
            raise ValueError("Dataset not found in this profile.")
        item = json.loads((directory / "dataset.json").read_text(encoding="utf-8"))
        rows, digest = load_examples(directory / "rows.jsonl")
        if digest != item["sha256"]:
            raise ValueError("The dataset changed after import. Import the updated file again.")
        return item, rows

    @staticmethod
    def hub_search(query: str) -> list[dict]:
        api = HfApi(token=False)
        return [{
            "id": item.id, "title": item.id, "url": f"https://huggingface.co/datasets/{item.id}",
            "license": next((tag[8:] for tag in item.tags or [] if tag.startswith("license:")), ""),
            "status": "hold" if item.id.casefold() == T01_REPO else "public",
        } for item in api.list_datasets(search=query, gated=False, limit=20, token=False) if not item.private]

    @staticmethod
    def hub_files(repo: str):
        validate_repo_id(repo)
        if "/" not in repo or repo.casefold() == T01_REPO:
            raise ValueError("Choose a public dataset that is eligible for training.")
        info = HfApi(token=False).dataset_info(repo, files_metadata=True, token=False, timeout=12)
        if info.gated or info.private or not info.sha:
            raise ValueError("Choose a public, ungated dataset.")
        files = [{"name": file.rfilename, "bytes": file.size} for file in info.siblings or []
                 if file.rfilename.endswith(".jsonl") and file.size is not None and 0 < file.size <= MAX_BYTES]
        return {"revision": info.sha, "files": files,
                "license": next((tag[8:] for tag in info.tags or [] if tag.startswith("license:")), "")}

    def hub_import(self, profile: str, repo: str, revision: str, filename: str):
        path = PurePosixPath(filename)
        if path.is_absolute() or ".." in path.parts or "\\" in filename:
            raise ValueError("Choose a JSONL file from the dataset.")
        info = self.hub_files(repo)
        if revision != info["revision"] or not any(item["name"] == filename for item in info["files"]):
            raise ValueError("The dataset changed or the file is no longer eligible. Select it again.")
        source = hf_hub_download(repo, filename, repo_type="dataset", revision=revision, token=False)
        return self.save(profile, Path(source), f"{repo} · {path.name}", "Hugging Face",
                         license_name=info["license"], url=f"https://huggingface.co/datasets/{repo}/tree/{revision}",
                         revision=revision)
