from __future__ import annotations

import base64
import hashlib
import hmac
import time
from dataclasses import dataclass

from fastapi import HTTPException, Request, Response, status

SESSION_COOKIE = "ltxstudio_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7


@dataclass(frozen=True)
class AuthManager:
    password: str
    secret: str

    def verify_password(self, candidate: str) -> bool:
        return hmac.compare_digest(candidate, self.password)

    def make_session(self) -> str:
        issued_at = str(int(time.time()))
        signature = hmac.new(self.secret.encode(), issued_at.encode(), hashlib.sha256).hexdigest()
        token = f"{issued_at}.{signature}"
        return base64.urlsafe_b64encode(token.encode()).decode()

    def verify_session(self, token: str | None) -> bool:
        if not token:
            return False
        try:
            decoded = base64.urlsafe_b64decode(token.encode()).decode()
            issued_at, signature = decoded.split(".", 1)
            expected = hmac.new(self.secret.encode(), issued_at.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signature, expected):
                return False
            return (time.time() - int(issued_at)) <= SESSION_TTL_SECONDS
        except Exception:
            return False

    def set_cookie(self, response: Response) -> None:
        response.set_cookie(
            SESSION_COOKIE,
            self.make_session(),
            httponly=True,
            samesite="lax",
            max_age=SESSION_TTL_SECONDS,
        )

    def clear_cookie(self, response: Response) -> None:
        response.delete_cookie(SESSION_COOKIE)


def require_auth(request: Request) -> None:
    manager: AuthManager = request.app.state.auth
    if not manager.verify_session(request.cookies.get(SESSION_COOKIE)):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Login required")
