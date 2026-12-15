"""Entry point for the standalone desktop distribution."""
from __future__ import annotations

import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()

import argparse
import errno
import logging
import os
import socket
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
import webbrowser

from core.config import load_config, workspace_dir
from core.resources import resource_path

logger = logging.getLogger(__name__)


def version() -> str:
    if getattr(sys, "frozen", False):
        return resource_path("packaged-version.txt").read_text(encoding="utf-8").strip()
    import tomllib

    with resource_path("pyproject.toml").open("rb") as metadata:
        return tomllib.load(metadata)["project"]["version"]


def choose_device(requested: str) -> str:
    # Hide GPUs before importing Torch, including for the independent embedding and training paths.
    if requested == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch

    if torch.cuda.is_available() and requested != "cpu":
        logger.info("Device: cuda (%s, PyTorch CUDA %s)", torch.cuda.get_device_name(), torch.version.cuda)
        return "cuda"
    reason = "selected by --device cpu" if requested == "cpu" else "CUDA is unavailable to PyTorch"
    logger.info("Device: cpu (%s)", reason)
    return "cpu"


def server_socket(port: int) -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            if port == 0 or exc.errno not in {errno.EADDRINUSE, 10048}:  # Address already in use.
                raise
            listener.bind(("127.0.0.1", 0))
            logger.info("Port %d is busy, using port %d", port, listener.getsockname()[1])
        listener.listen(socket.SOMAXCONN)
    except BaseException:
        listener.close()
        raise
    return listener


def verify_cpu_inference() -> None:
    import torch
    from transformers import AutoModelForCausalLM, LlamaConfig

    model = AutoModelForCausalLM.from_config(LlamaConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=16,
    )).eval()
    inputs = torch.tensor([[1, 2]], device="cpu")
    with torch.inference_mode():
        result = model(input_ids=inputs).logits
    if result.shape != (1, 2, 16) or not torch.isfinite(result).all().item():
        raise RuntimeError("Tiny CPU inference produced invalid output")
    logger.info("Tiny CPU Transformers inference passed")


def prepare_first_model(catalog, workspace: Path) -> None:
    from models.catalog import ModelCatalogError

    if os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}:
        logger.info("Hugging Face offline mode is enabled. Local inference needs cached or imported weights.")
        return
    marker = workspace / ".initial-model-attempted"
    try:
        # Exclusive creation prevents two desktop launches from starting the same download.
        with marker.open("x", encoding="utf-8") as file:
            file.write("smollm2-135m\n")
    except FileExistsError:
        return
    try:
        state = catalog.start_download("smollm2-135m")
        logger.info("First-run model: %s. Follow progress in Models.", state["message"])
    except ModelCatalogError as exc:
        logger.warning("First-run model could not be queued: %s", exc)


def run_server(args, home: Path) -> int:
    import uvicorn

    device = choose_device(args.device)
    from app.web import build_web_app

    cfg = load_config(None if args.selftest else args.config)
    if cfg.share or cfg.server_name not in {"127.0.0.1", "localhost"}:
        raise ValueError("Local deployment requires a loopback server address and share: false")
    if args.selftest:
        cfg.data_dir = home / "data"
        cfg.index_dir = home / "indexes"
        cfg.conversations_dir = home / "conversations"
        cfg.models_dir = home / "models_store"
    elif args.models_dir:
        cfg.models_dir = args.models_dir.expanduser().resolve()
    cfg.models_dir.mkdir(parents=True, exist_ok=True)

    cfg.model = replace(cfg.model, device=device)
    app = build_web_app(cfg, desktop_device=device)
    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", ws="none",
        lifespan="off", access_log=False, proxy_headers=False, log_config=None,
    ))
    outcome = []
    with server_socket(0 if args.selftest else args.port) as listener:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/"
        logger.info("Lawyer AI %s at %s", version(), url)

        def after_start():
            try:
                opener = build_opener(ProxyHandler({}))
                deadline = monotonic() + 30
                while True:
                    try:
                        with opener.open(url + "health", timeout=1) as response:
                            if response.status == 200:
                                break
                    except (URLError, TimeoutError):
                        pass
                    if server.should_exit or monotonic() >= deadline:
                        raise RuntimeError("Server did not become healthy")
                    sleep(0.1)
                if args.selftest:
                    for path, expected in (("", b"Lawyer AI"), ("styles.css", b".settings"), ("app.js", b"/api/session")):
                        with opener.open(url + path, timeout=3) as response:
                            if expected not in response.read():
                                raise RuntimeError(f"Unexpected bundled resource: /{path}")
                    verify_cpu_inference()
                    outcome.append(True)
                    logger.info("Self-test passed")
                else:
                    if not args.no_browser and not webbrowser.open(url):
                        logger.warning("Open %s in your browser", url)
                    if getattr(sys, "frozen", False) and not args.models_dir and cfg.answer_mode != "model":
                        prepare_first_model(app.state.desktop_catalog, home)
            except Exception:
                logger.exception("Self-test failed" if args.selftest else "Could not open the browser")
            finally:
                if args.selftest:
                    server.should_exit = True

        Thread(target=after_start, daemon=True).start()
        server.run(sockets=[listener])
    return int(not server.started or (args.selftest and not outcome))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the standalone Lawyer AI workspace.")
    parser.add_argument("--version", action="version", version=f"Lawyer AI {version()}")
    parser.add_argument("--port", type=int, help="Preferred local HTTP port (default: LAWYER_PORT or 8000; 0 for a free port)")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--config", help="Path to a YAML configuration")
    parser.add_argument("--selftest", action="store_true", help="Check the server, frontend, and tiny offline CPU inference")
    args = parser.parse_args(argv)
    if not args.selftest:
        try:
            args.port = args.port if args.port is not None else int(os.getenv("LAWYER_PORT", "8000"))
            if not 0 <= args.port <= 65535:
                raise ValueError
        except ValueError:
            parser.error("The port must be an integer between 0 and 65535.")

    def launch(home: Path) -> int:
        os.environ.setdefault("HF_HOME", str(home / "cache" / "huggingface"))
        os.environ.setdefault("TORCH_HOME", str(home / "cache" / "torch"))
        os.environ.setdefault("XDG_CACHE_HOME", str(home / "cache"))
        home.mkdir(parents=True, exist_ok=True)
        handlers = []
        # Windows cannot remove the temporary self-test directory while its log is open.
        if not (args.selftest and sys.platform == "win32"):
            handlers.append(logging.FileHandler(home / "lawyer-ai.log", encoding="utf-8"))
        if sys.stderr is not None:
            handlers.append(logging.StreamHandler())
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
            handlers=handlers,
        )
        try:
            return run_server(args, home)
        except Exception:
            logger.exception("Could not start Lawyer AI")
            return 1

    if args.selftest:
        os.environ.pop("AI_LAWYER_CONFIG", None)
        with TemporaryDirectory(prefix="lawyer-ai-selftest-") as directory:
            os.environ["AI_LAWYER_HOME"] = directory
            os.environ["HF_HUB_OFFLINE"] = "1"
            return launch(Path(directory))
    return launch(workspace_dir())


if __name__ == "__main__":
    raise SystemExit(main())
