"""Private service identities. Use a secret manager and managed keys for deployment."""

import argparse
import hashlib
import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from cryptography.fernet import Fernet

from studio.vault import Vault


@dataclass(frozen=True)
class User:
    app: str
    actor: str
    role: str


def make_config(path, apps):
    if path.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Keep credentials outside the checkout")
    if len(set(apps)) != len(apps) or not all(
        a.isascii() and a.isalnum() and len(a) < 25 for a in apps
    ):
        raise ValueError("Use distinct alphanumeric app names")
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    users = {}
    for app in apps:
        for actor, role in [
            ("integration", "app"),
            ("first", "review"),
            ("second", "review"),
            ("operator", "admin"),
        ]:
            key = secrets.token_urlsafe(36)
            (path / f"{app}-{actor}.token").write_text(key)
            users[hashlib.sha256(key.encode()).hexdigest()] = vars(
                User(app, actor, role)
            )
    (path / "config.json").write_text(
        json.dumps({"key": Fernet.generate_key().decode(), "users": users})
    )


def private(path=None):
    root = path or os.getenv("BOLIFIX_PRIVATE_DIR")
    if not root:
        return {}, None
    path = Path(root)
    if path.stat().st_mode & 0o077:
        raise ValueError("Private directory must be mode 0700")
    config = json.loads((path / "config.json").read_text())
    return {key: User(**u) for key, u in config["users"].items()}, Vault(
        path / "vault.sqlite3", config["key"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("apps", nargs="+")
    opts = parser.parse_args()
    make_config(opts.directory, opts.apps)
