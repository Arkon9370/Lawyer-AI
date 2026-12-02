"""Installed command-line entry point for Lawyer AI."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import shutil
import sys

COMMANDS = {
    "serve": ("serve", "start the local web app"),
    "ingest": ("ingest", "build an index from legal or document files"),
    "evaluate": ("evaluate", "measure retrieval against a labeled benchmark"),
    "normalize-official": ("legal.normalize_official", "normalize the nine pinned official PDFs"),
    "audit": ("training.audit", "check the pinned T01 training dataset"),
}


def version() -> str:
    try:
        return importlib.metadata.version("lawyer-ai")
    except importlib.metadata.PackageNotFoundError:
        return "development"


def doctor(argv):
    from core.config import load_config, workspace_dir
    from models.catalog import ModelCatalog

    parser = argparse.ArgumentParser(description="Check this installation and its local workspace.")
    parser.add_argument("--config")
    options = parser.parse_args(argv)
    try:
        cfg = load_config(options.config)
        catalog = ModelCatalog(None, import_dir=cfg.models_dir)
        inventory = catalog.inventory()
        diagnostics = {
            "version": version(),
            "workspace": str(workspace_dir()),
            "index": str(cfg.index_dir),
            "models": inventory["models_dir"],
            "ocr": shutil.which("tesseract"),
            "hardware": inventory["hardware"],
        }
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Could not inspect the installation: {exc}\n")
    print(json.dumps(diagnostics, indent=2))


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if not arguments:
        return importlib.import_module("serve").main([])
    command, *rest = arguments
    if command in COMMANDS:
        return importlib.import_module(COMMANDS[command][0]).main(rest)
    if command == "doctor":
        return doctor(rest)
    descriptions = ["  " + name.ljust(21) + help_text for name, (_, help_text) in COMMANDS.items()]
    descriptions.append("  " + "doctor".ljust(21) + "report paths, hardware, and optional runtimes")
    parser = argparse.ArgumentParser(
        prog="lawyer-ai", description="Local Indian legal research workspace.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog="commands\n" + "\n".join(descriptions),
    )
    parser.add_argument("--version", action="version", version=f"Lawyer AI {version()}")
    parser.parse_args(arguments)


if __name__ == "__main__":
    main()
