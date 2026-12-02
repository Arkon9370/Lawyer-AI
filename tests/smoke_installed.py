"""Verify the installed console script and live server outside the source tree."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import version as installed_version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import httpx
import pymupdf
from docx import Document
from core.config import SOURCE_CHECKOUT


def command(executable, directory, env, *arguments):
    return subprocess.run(
        [executable, *arguments], cwd=directory, env=env, text=True,
        capture_output=True, check=True, timeout=30,
    ).stdout


@contextmanager
def server(executable, directory, env, client):
    port = client.base_url.port
    log = directory / "server.log"
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [executable, "serve", "--port", str(port)], cwd=directory, env=env,
            stdout=output, stderr=subprocess.STDOUT,
        )
    try:
        deadline = monotonic() + 25
        while monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(log.read_text(encoding="utf-8"))
            try:
                if client.get("/").is_success:
                    break
            except httpx.TransportError:
                sleep(0.12)
        else:
            raise RuntimeError(log.read_text(encoding="utf-8"))
        yield
    finally:
        process.terminate()
        process.wait(timeout=12)


def get_session(client):
    response = client.post("/api/session")
    response.raise_for_status()
    data = response.json()
    return {"X-Workspace": data["token"]}, data


def ask(client, headers, query, source):
    response = client.post("/api/answer", headers=headers, json={
        "query": query, "sources": source, "legal_editions": "current",
    })
    response.raise_for_status()
    return response.json()


def upload(client, headers, name, content):
    return client.post(
        "/api/documents", headers=headers,
        data={"words": "100"}, files={"upload": (name, content, "application/octet-stream")},
    )


def main():
    assert not SOURCE_CHECKOUT, "Run this command with an installed release, outside the checkout."
    executable = Path(sys.executable).with_name("lawyer-ai.exe" if os.name == "nt" else "lawyer-ai")
    with TemporaryDirectory(prefix="lawyer ai release ") as temporary:
        root = Path(temporary)
        state = root / "workspace state"
        env = dict(os.environ, AI_LAWYER_HOME=str(state), HF_HUB_OFFLINE="1", PYTHONUTF8="1")
        env.pop("AI_LAWYER_CONFIG", None)
        env.pop("PYTHONPATH", None)
        version = command(executable, root, env, "--version").strip()
        assert version == f"Lawyer AI {installed_version('lawyer-ai')}"
        doctor = json.loads(command(executable, root, env, "doctor"))
        assert Path(doctor["workspace"]) == state
        assert not Path(doctor["index"]).is_relative_to(sys.prefix)
        default_env = dict(env)
        default_env.pop("AI_LAWYER_HOME", None)
        default = json.loads(command(executable, root, default_env, "doctor"))
        assert not Path(default["workspace"]).is_relative_to(sys.prefix)
        for subcommand in ("ingest", "evaluate", "normalize-official", "audit"):
            assert "usage:" in command(executable, root, env, subcommand, "--help").lower()

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
            with server(executable, root, env, client):
                assert get_session(client)[1]["library"] == []
                assert "Answer settings" in client.get("/").text
                assert "function applySettings" in client.get("/app.js").text
                asset = client.get("/styles.css")
                assert "text/css" in asset.headers["content-type"]
                assert asset.headers["cache-control"] == "no-store"
                assert "frame-ancestors 'none'" in asset.headers["content-security-policy"]
                assert client.post("/api/session", headers={"Origin": "https://example.test"}).status_code == 403
                assert client.get("/", headers={"Host": "example.test"}).status_code == 400

            corpus = root / "fixture corpus.json"
            corpus.write_text(json.dumps([{
                "document_id": "release-fixture",
                "title": "Synthetic release fixture",
                "section": "7",
                "status": "in_force",
                "text": "The harbor lantern is inspected weekly under this synthetic release fixture.",
            }]), encoding="utf-8")
            benchmark = root / "benchmark.json"
            benchmark.write_text(json.dumps([{
                "query": "harbor lantern inspected", "relevant_chunk_ids": ["release-fixture::7"],
            }]), encoding="utf-8")
            command(executable, root, env, "ingest", "--legal-corpus", str(corpus))
            metrics = json.loads(command(
                executable, root, env, "evaluate", "--corpus", str(corpus), "--benchmark", str(benchmark),
            ))
            assert metrics["recall@1"] == 1

            with server(executable, root, env, client):
                first, data = get_session(client)
                second, _ = get_session(client)
                assert len(data["library"]) == 1
                exact = ask(client, first, "harbor lantern inspected", "legal")
                assert exact["sources"][0]["document_id"] == "release-fixture"
                assert client.get("/api/models", headers=first).is_success
                assert not client.get("/api/training/audit", headers=first).json()["available"]

                assert upload(client, first, "lease.txt", b"The deposit is refunded in seven business days.").is_success
                document = Document()
                document.add_paragraph("The notice period is forty calendar days.")
                docx = root / "notice.docx"
                document.save(docx)
                assert upload(client, first, docx.name, docx.read_bytes()).is_success
                with pymupdf.open() as pdf:
                    page = pdf.new_page()
                    page.insert_text((72, 72), "The renewal fee is twelve hundred rupees.")
                    pdf_bytes = pdf.tobytes()
                    scan = pdf.new_page()
                    scan.insert_text((72, 72), "The scanned permit identifies the eastern warehouse.")
                    image = scan.get_pixmap(dpi=180).tobytes("png")
                assert upload(client, first, "renewal.pdf", pdf_bytes).is_success
                assert upload(client, first, "broken.docx", b"invalid").status_code == 422
                assert "seven business days" in ask(client, first, "deposit refunded", "uploads")["answer"]
                assert "forty calendar days" in ask(client, first, "notice period", "uploads")["answer"]
                assert "twelve hundred" in ask(client, first, "renewal fee", "uploads")["answer"]
                assert ask(client, second, "deposit refunded", "uploads")["abstained"]
                assert ask(client, first, "deposit refunded", "legal")["abstained"]
                if doctor["ocr"]:
                    indexed = upload(client, first, "scanned.png", image)
                    assert indexed.is_success, indexed.text
                    scan = ask(client, first, "permit eastern warehouse", "uploads")
                    assert any(source["source_filename"] == "scanned.png" for source in scan["sources"])
                assert client.delete("/api/conversation", headers=first).is_success
                assert client.delete("/api/session", headers=first).is_success
                assert client.get("/api/models", headers=first).status_code == 401

    print(json.dumps({
        "version": version,
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "checks": [
            "installed console script and user storage", "loopback server and web assets",
            "origin and host protections", "empty initial library",
            "ingestion and benchmark CLI", "restart and persisted index",
            "TXT, DOCX and PDF extraction", "invalid upload recovery",
            "source filtering and session isolation", "session deletion",
        ],
        "ocr": "passed" if doctor["ocr"] else "skipped (Tesseract unavailable)",
        "hub_offline": True,
    }))


if __name__ == "__main__":
    main()
