"""Run the local Lawyer AI interface."""
from __future__ import annotations

import argparse
import logging

from core.config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Path to a YAML configuration")
    parser.add_argument("--port", type=int, help="Override the local listening port")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        cfg = load_config(args.config)
        if cfg.share or cfg.server_name not in {"127.0.0.1", "localhost"}:
            raise ValueError("Local deployment requires a loopback server address and share: false.")
        port = cfg.server_port if args.port is None else args.port
        if not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("The server port must be between 1 and 65535.")
        import uvicorn

        from app.web import build_web_app

        uvicorn.run(build_web_app(cfg), host=cfg.server_name, port=port, access_log=False, proxy_headers=False)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Could not start Lawyer AI: {exc}\n")


if __name__ == "__main__":
    main()
