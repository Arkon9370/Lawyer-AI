"""Verify the installed console script and live server outside the source tree."""
from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
from contextlib import closing, contextmanager
from importlib.metadata import version as installed_version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import httpx
import pypdfium2
import pypdfium2.raw as pdfium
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


def text_pdf_page(pdf, text):
    with closing(pdf.new_page(540, 220)) as page:
        obj = pdfium.FPDFPageObj_NewTextObj(pdf, b"Helvetica", 17)
        assert obj
        encoded = (text + "\0").encode("utf-16-le")
        characters = (ctypes.c_uint16 * (len(encoded) // 2)).from_buffer_copy(encoded)
        assert pdfium.FPDFText_SetText(obj, characters)
        pdfium.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 36, 150)
        page.insert_obj(pypdfium2.PdfTextObj(obj))
        page.gen_content()


def pdf_fixtures(with_ocr):
    embedded = BytesIO()
    with pypdfium2.PdfDocument.new() as pdf:
        text_pdf_page(pdf, "The renewal fee is twelve hundred rupees.")
        pdf.save(embedded)
    if not with_ocr:
        return embedded.getvalue(), b"", b""

    png = BytesIO()
    image_pdf = BytesIO()
    with pypdfium2.PdfDocument.new() as pdf:
        text_pdf_page(pdf, "The scanned permit identifies the eastern warehouse.")
        with closing(pdf[0]) as page, closing(page.render(scale=2.5)) as bitmap, bitmap.to_pil() as image:
            image.save(png, format="PNG")
            with image.convert("RGB") as rgb:
                rgb.save(image_pdf, format="PDF", resolution=180)
    mixed = BytesIO()
    with pypdfium2.PdfDocument(embedded.getvalue()) as pdf, pypdfium2.PdfDocument(image_pdf.getvalue()) as scan:
        pdf.import_pages(scan)
        pdf.save(mixed)
    return embedded.getvalue(), png.getvalue(), mixed.getvalue()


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
                pdf_bytes, image, mixed = pdf_fixtures(doctor["ocr"])
                text_upload = upload(client, first, "renewal.pdf", pdf_bytes)
                assert text_upload.is_success, text_upload.text
                assert text_upload.json()["documents"][-1]["ocr_pages"] == []
                assert upload(client, first, "broken.pdf", b"invalid").status_code == 422
                assert upload(client, first, "broken.docx", b"invalid").status_code == 422
                assert "seven business days" in ask(client, first, "deposit refunded", "uploads")["answer"]
                assert "forty calendar days" in ask(client, first, "notice period", "uploads")["answer"]
                assert "twelve hundred" in ask(client, first, "renewal fee", "uploads")["answer"]
                assert ask(client, second, "deposit refunded", "uploads")["abstained"]
                assert ask(client, first, "deposit refunded", "legal")["abstained"]
                if doctor["ocr"]:
                    indexed = upload(client, first, "mixed.pdf", mixed)
                    assert indexed.is_success, indexed.text
                    assert indexed.json()["documents"][-1]["ocr_pages"] == [2]
                    scan = ask(client, first, "permit eastern warehouse", "uploads")
                    assert any(
                        source["source_filename"] == "mixed.pdf" and source["page"] == 2
                        for source in scan["sources"]
                    )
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
        "ocr": "PNG and mixed PDF passed" if doctor["ocr"] else "skipped (Tesseract unavailable)",
        "hub_offline": True,
    }))


if __name__ == "__main__":
    main()
