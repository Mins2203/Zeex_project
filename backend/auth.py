"""JWT auth + local users.json. Two roles: admin, viewer."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import jwt
from fastapi import Depends, Header, HTTPException
from passlib.hash import bcrypt
from pydantic import BaseModel


class UserOut(BaseModel):
    username: str
    role: str


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    token: str
    user: UserOut


class AuthService:
    def __init__(self, users_path: Path, jwt_secret: str, jwt_expiry_hours: int):
        self.users_path = Path(users_path)
        self.jwt_secret = jwt_secret
        self.jwt_expiry_seconds = int(jwt_expiry_hours) * 3600
        self._users: dict[str, dict] = {}
        self._mtime: float = 0.0
        self.reload()

    def reload(self) -> None:
        if not self.users_path.exists():
            self._users = {}
            self._mtime = 0.0
            return
        data = json.loads(self.users_path.read_text(encoding="utf-8"))
        users = data.get("users") or []
        self._users = {u["username"]: u for u in users if "username" in u}
        try:
            self._mtime = self.users_path.stat().st_mtime
        except Exception:
            self._mtime = 0.0

    def _reload_if_changed(self) -> None:
        try:
            current = self.users_path.stat().st_mtime
        except Exception:
            return
        if current != self._mtime:
            self.reload()

    def authenticate(self, username: str, password: str) -> Optional[dict]:
        self._reload_if_changed()
        u = self._users.get(username)
        if not u:
            return None
        try:
            ok = bcrypt.verify(password, u["password_hash"])
        except Exception:
            ok = False
        if not ok:
            return None
        return u

    def make_token(self, user: dict) -> str:
        now = int(time.time())
        payload = {
            "sub": user["username"],
            "role": user.get("role", "viewer"),
            "iat": now,
            "exp": now + self.jwt_expiry_seconds,
        }
        return jwt.encode(payload, self.jwt_secret, algorithm="HS256")

    def decode(self, token: str) -> dict:
        try:
            return jwt.decode(token, self.jwt_secret, algorithms=["HS256"])
        except jwt.ExpiredSignatureError:
            raise HTTPException(status_code=401, detail="Token expired")
        except jwt.InvalidTokenError:
            raise HTTPException(status_code=401, detail="Invalid token")


_AUTH: Optional[AuthService] = None


def init_auth(svc: AuthService) -> None:
    global _AUTH
    _AUTH = svc


def get_auth() -> AuthService:
    if _AUTH is None:
        raise RuntimeError("Auth service not initialised")
    return _AUTH


def _extract_token(authorization: Optional[str]) -> str:
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(status_code=401, detail="Bad Authorization header")
    return parts[1]


def require_user(authorization: Optional[str] = Header(default=None)) -> dict:
    token = _extract_token(authorization)
    return get_auth().decode(token)


def require_admin(user: dict = Depends(require_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin role required")
    return user
