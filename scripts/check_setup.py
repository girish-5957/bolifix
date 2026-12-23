"""Report local prerequisites without printing any credential, token or private path."""

from __future__ import annotations

import argparse
import os
import sys
from importlib.util import find_spec
from pathlib import Path

import requests


def checks():
    def installed(*names):
        return all(find_spec(name) is not None for name in names)

    result = {}
    result["core"] = (
        sys.version_info >= (3, 11)
        and installed(
            "fastapi",
            "uvicorn",
            "pocketsphinx",
            "gnani",
            "scipy",
            "cryptography",
            "sklearn",
            "langgraph",
            "mcp",
            "sqlite_vec",
            "websockets",
        ),
        "Install requirements.txt with Python 3.12",
    )
    folder = os.getenv("BOLIFIX_PRIVATE_DIR")
    result["vault"] = (
        bool(
            folder
            and (Path(folder) / "config.json").is_file()
            and not Path(folder).stat().st_mode & 0o077
        ),
        "Initialize a private directory with studio.config and export BOLIFIX_PRIVATE_DIR",
    )
    result["gnani"] = (
        bool(os.getenv("GNANI_API_KEY", "").strip()),
        "Set GNANI_API_KEY securely for the server",
    )
    model = os.getenv("BOLIFIX_WHISPER_DIR")
    result["whisper"] = (
        bool(
            model
            and installed("faster_whisper")
            and all(
                (Path(model) / file).is_file()
                for file in ("model.bin", "config.json", "tokenizer.json")
            )
        ),
        "Install requirements-ml.txt and set BOLIFIX_WHISPER_DIR to a local CTranslate2 model",
    )
    result["train"] = (
        installed("torch", "transformers"),
        "Install the optional PyTorch and Transformers packages",
    )
    result["coach"] = (
        False,
        "Install a tool-capable Ollama model, start Ollama and set BOLIFIX_OLLAMA_MODEL",
    )
    if os.getenv("BOLIFIX_OLLAMA_MODEL"):
        try:
            response = requests.get(
                "http://127.0.0.1:11434/api/tags", timeout=2, allow_redirects=False
            )
            response.raise_for_status()
            names = {m["name"] for m in response.json()["models"]}
            configured = {
                os.getenv("BOLIFIX_OLLAMA_MODEL"),
                os.getenv("BOLIFIX_CRITIC_MODEL"),
            } - {None, ""}
            if all(name in names or name + ":latest" in names for name in configured):
                result["coach"] = (True, "")
        except (requests.RequestException, KeyError, ValueError, TypeError):
            pass
    try:
        from studio.phone import Settings

        Settings.load()
        result["phone"] = (True, "")
    except (ImportError, ValueError):
        result["phone"] = (
            False,
            "Install requirements-phone.txt and configure the five voice settings",
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require",
        nargs="+",
        default=["core"],
        choices=["core", "vault", "gnani", "whisper", "train", "coach", "phone"],
    )
    options = parser.parse_args()
    result = checks()
    print(
        "Local prerequisite checks only. Live credentials and model quality are not verified."
    )
    for name, (ok, hint) in result.items():
        print(
            f"{name:10} {'present' if ok else 'missing' if name in options.require else 'optional'}  {'' if ok else hint}"
        )
    return 0 if all(result[name][0] for name in options.require) else 1


if __name__ == "__main__":
    sys.exit(main())
