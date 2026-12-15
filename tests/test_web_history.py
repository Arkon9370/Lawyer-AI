from fastapi.testclient import TestClient

from app.web import build_web_app
from core.config import AppConfig


def workspace(client):
    data = client.post("/api/session").raise_for_status().json()
    return {"X-Workspace": data["token"]}, data["profile"]


def test_profiles_keep_private_chats_after_restart(tmp_path, monkeypatch):
    config = AppConfig(index_dir=tmp_path / "indexes", conversations_dir=tmp_path / "chats", answer_mode="model")
    prompts = []

    class LocalModel:
        def generate(self, prompt, **kwargs):
            prompts.append(prompt)
            return "**A direct answer.**"

    monkeypatch.setattr("app.web.load_llm", lambda _: LocalModel())
    address = "http://127.0.0.1"
    credentials = {"name": "researcher-a", "password": "a-long-test-password"}
    with TestClient(build_web_app(config), base_url=address) as first:
        guest, profile = workspace(first)
        assert profile is None
        assert first.get("/api/history", headers=guest).json()["conversations"] == []
        registered = first.post("/api/profiles", json=credentials)
        assert registered.status_code == 201
        assert "HttpOnly" in registered.headers["set-cookie"]
        assert "SameSite=strict" in registered.headers["set-cookie"]
        headers, profile = workspace(first)
        assert profile == {"name": credentials["name"]}
        original = first.post("/api/answer", headers=headers, json={
            "query": "Private alpha question", "mode": "local", "retrieval": "off",
        }).raise_for_status().json()
        identifier = original["conversation_id"]
        assert identifier
        first.delete("/api/conversation", headers=headers).raise_for_status()
        another = first.post("/api/answer", headers=headers, json={
            "query": "Separate matter", "mode": "local", "retrieval": "off",
        }).raise_for_status().json()
        assert another["conversation_id"] != identifier
        assert "Private alpha question" not in prompts[-1]
        saved_cookies = dict(first.cookies)

    app = build_web_app(config)
    with TestClient(app, base_url=address, cookies=saved_cookies) as resumed:
        headers, profile = workspace(resumed)
        assert profile == {"name": credentials["name"]}
        rows = resumed.get("/api/history", headers=headers).raise_for_status().json()["conversations"]
        assert [row["title"] for row in rows] == ["Separate matter", "Private alpha question"]
        thread = resumed.post(f"/api/history/{identifier}/open", headers=headers).raise_for_status().json()
        assert thread["turns"][0]["question"] == "Private alpha question"
        assert "<strong>A direct answer.</strong>" in thread["turns"][0]["reply"]["answer_html"]
        resumed.post("/api/answer", headers=headers, json={
            "query": "Can you expand on that?", "mode": "local", "retrieval": "off",
        }).raise_for_status()
        assert "Private alpha question" in prompts[-1] and "Separate matter" not in prompts[-1]

        with TestClient(app, base_url=address) as second:
            second.post("/api/profiles", json={
                "name": "researcher-b", "password": "another-long-password",
            }).raise_for_status()
            second_headers, _ = workspace(second)
            assert second.get("/api/history", headers=second_headers).json()["conversations"] == []
            assert second.post(f"/api/history/{identifier}/open", headers=second_headers).status_code == 404
            assert second.get("/api/history", headers=headers).status_code == 401
        resumed.delete("/api/login", headers=headers).raise_for_status()
        assert resumed.get("/api/history", headers=headers).status_code == 401
        assert resumed.post("/api/login", json={**credentials, "password": "incorrect-password"}).status_code == 401
        resumed.post("/api/login", json=credentials).raise_for_status()
        signed_in, _ = workspace(resumed)
        assert len(resumed.get("/api/history", headers=signed_in).json()["conversations"]) == 2

    database = (config.conversations_dir / "history.sqlite3").read_bytes()
    assert credentials["password"].encode() not in database
    assert all(token.encode() not in database for token in saved_cookies.values())
