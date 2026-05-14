"""Set or update a user's password in users.json.

Usage:
    python update_user.py admin
    python update_user.py viewer

You'll be prompted for the password (hidden input). The file is rewritten
in place with a fresh bcrypt hash. Restart the backend afterwards:
    sudo systemctl restart zeex-backend
"""
from __future__ import annotations

import json
import sys
from getpass import getpass
from pathlib import Path

from passlib.hash import bcrypt

USERS_PATH = Path(__file__).resolve().parent / "users.json"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python update_user.py <username>", file=sys.stderr)
        return 2

    username = argv[1].strip()
    if not USERS_PATH.exists():
        print(f"ERROR: {USERS_PATH} not found", file=sys.stderr)
        return 1

    data = json.loads(USERS_PATH.read_text(encoding="utf-8"))
    users = data.get("users") or []

    pwd1 = getpass(f"New password for '{username}': ")
    pwd2 = getpass("Confirm password: ")
    if pwd1 != pwd2:
        print("ERROR: passwords do not match", file=sys.stderr)
        return 1
    if not pwd1:
        print("ERROR: empty password", file=sys.stderr)
        return 1

    new_hash = bcrypt.hash(pwd1)
    found = False
    for u in users:
        if u.get("username") == username:
            u["password_hash"] = new_hash
            found = True
            break
    if not found:
        role = input(f"User '{username}' not found. Create as role [admin/viewer]: ").strip() or "viewer"
        if role not in ("admin", "viewer"):
            print("ERROR: role must be 'admin' or 'viewer'", file=sys.stderr)
            return 1
        users.append({"username": username, "role": role, "password_hash": new_hash})
        data["users"] = users

    USERS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"OK: updated '{username}' in {USERS_PATH}")
    print("Restart the backend so the change takes effect:")
    print("    sudo systemctl restart zeex-backend")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
