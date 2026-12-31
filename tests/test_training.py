import json
from types import SimpleNamespace
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from app.web import build_web_app
from core.config import AppConfig
from training.data import load_examples, practice_examples, split_examples
from training.library import DatasetLibrary


def test_group_split_and_conflicting_rows(tmp_path):
    train, evaluation = split_examples(practice_examples())
    assert len(train) == 28 and len(evaluation) == 4
    assert {row.group for row in train}.isdisjoint(row.group for row in evaluation)
    path = tmp_path / "conflict.jsonl"
    path.write_text(
        json.dumps({"prompt": " Same prompt ", "completion": "First answer"}) + "\n"
        + json.dumps({"instruction": "same prompt", "response": "Different answer"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicting answer"):
        load_examples(path)


def test_hub_import_uses_selected_public_file_and_is_private(tmp_path, monkeypatch):
    source = tmp_path / "train.jsonl"
    source.write_text("".join(
        json.dumps({"question": f"What is term {index}?", "answer": f"Example {index}."}) + "\n"
        for index in range(8)
    ), encoding="utf-8")
    revision = "a" * 40
    monkeypatch.setattr("training.library.HfApi.dataset_info", lambda *args, **kwargs: SimpleNamespace(
        gated=False, private=False, sha=revision, tags=["license:cc0-1.0"],
        siblings=[SimpleNamespace(rfilename="train.jsonl", size=source.stat().st_size)],
    ))

    def download(repo, filename, **kwargs):
        assert (repo, filename) == ("demo/legal", "train.jsonl")
        assert kwargs == {"repo_type": "dataset", "revision": revision, "token": False}
        return str(source)

    monkeypatch.setattr("training.library.hf_hub_download", download)
    library = DatasetLibrary(tmp_path / "library")
    with pytest.raises(ValueError, match="changed"):
        library.hub_import("first", "demo/legal", "b" * 40, "train.jsonl")
    imported = library.hub_import("first", "demo/legal", revision, "train.jsonl")
    assert imported["license"] == "cc0-1.0"
    assert len(library.load("first", imported["id"])[1]) == 8
    with pytest.raises(ValueError, match="not found"):
        library.load("second", imported["id"])


def test_training_routes_preserve_audit_hold_and_adapter_ownership(tmp_path, monkeypatch):
    def mock_train(base, rows, output, options, cancel, update):
        assert len(rows) == 32 and options.max_steps == 2
        update(phase="training", step=2, steps=2, device="cpu")
        output.mkdir()
        (output / "adapter_model.safetensors").write_bytes(b"fixture")
        return {"steps": 2, "evaluation_loss_before": 2.0, "evaluation_loss_after": 1.9}

    monkeypatch.setattr("training.jobs.runtime_available", lambda: True)
    monkeypatch.setattr("training.jobs.train_adapter", mock_train)
    monkeypatch.setattr("app.web.ModelCatalog.training_base", lambda self, identifier: tmp_path)
    app = build_web_app(AppConfig(
        index_dir=tmp_path / "indexes", conversations_dir=tmp_path / "conversations",
        data_dir=tmp_path / "data", models_dir=tmp_path / "models",
    ))

    def sign_in(client, name):
        client.post("/api/profiles", json={"name": name, "password": "long-fixture-password"}).raise_for_status()
        session = client.post("/api/session").raise_for_status().json()
        return {"X-Workspace": session["token"]}

    with TestClient(app, base_url="http://127.0.0.1") as first:
        owner = sign_in(first, "training-owner")
        assert first.get("/api/training/datasets", headers=owner, params={"q": "contract"}).json()["datasets"][0]["id"] == "practice"
        options = {"dataset": "t01", "model": "smollm2-135m", "max_steps": 2}
        assert first.post("/api/training/jobs", headers=owner, json=options).status_code == 409
        options["dataset"] = "practice"
        job = first.post("/api/training/jobs", headers=owner, json=options).raise_for_status().json()
        assert job["phase"] == "queued"
        deadline = monotonic() + 5
        while True:
            result = first.get("/api/training", headers=owner).raise_for_status().json()["jobs"][0]
            if result["phase"] == "completed":
                break
            assert monotonic() < deadline, result
            sleep(0.01)
        adapter = f"adapter-{job['id']}"
        assert adapter in {model["id"] for model in first.get("/api/models", headers=owner).json()["models"]}
        with TestClient(app, base_url="http://127.0.0.1") as second:
            other = sign_in(second, "training-other")
            assert second.get("/api/training", headers=other).json()["jobs"] == []
            assert adapter not in {model["id"] for model in second.get("/api/models", headers=other).json()["models"]}
            response = second.post("/api/answer", headers=other, json={
                "mode": "local", "local_model": adapter, "retrieval": "off", "query": "Test question",
            })
            assert response.status_code == 409


def test_reading_exam_flags_a_model_that_got_worse():
    from training import exam

    held_out = [row for row in practice_examples() if row.group == "notice"]
    answers = {exam.question(clause, asked): expected for clause, asked, expected in exam.CLAUSES}
    assert sorted(answers.values()).count("yes") * 2 == len(exam.CLAUSES)

    good = exam.sit(lambda prompt: answers.get(prompt, "It does not say."), held_out)
    always_yes = exam.sit(lambda prompt: "Yes." if prompt in answers else "The clause specifies **5 days**.", held_out)
    assert good["reading"] == len(exam.CLAUSES) and always_yes["reading"] == len(exam.CLAUSES) // 2
    # The second model matches the training format better, yet reads half the clauses wrongly.
    assert always_yes["held_out"] > good["held_out"]
    assert exam.verdict(good, always_yes) == "worse"
    assert exam.verdict(good, good) == "unchanged"
    # Matching the answers more closely is no improvement while the model is still guessing.
    assert exam.verdict({**always_yes, "held_out": 0.1}, always_yes) == "guessing"
    assert exam.verdict({**good, "held_out": 0.1}, good | {"held_out": 0.9}) == "better"
