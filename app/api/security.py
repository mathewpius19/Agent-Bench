"""Admin check for upload, trace and live-run routes. AI-written plumbing.

Two ways in, and the browser holds neither credential:
- A trusted local caller: TRUST_LOOPBACK=true and the request comes from this
  machine. This is how the local UI works.
- X-Admin-Key matching ADMIN_API_KEY, which the server reads from its environment
  or SECRETS_DIR (see app/core/config.py). For scripts and CI, injected from a vault.
"""

import hmac
from ipaddress import ip_address

from fastapi import Depends, Header, HTTPException, Request

from app.api.dependencies import get_settings
from app.core.config import Settings


def is_loopback(request: Request) -> bool:
    host = request.client.host if request.client else ""
    try:
        return ip_address(host).is_loopback
    except ValueError:  # "testclient", a hostname, or nothing
        return False


def require_admin(
    request: Request,
    x_admin_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    if settings.trust_loopback and is_loopback(request):
        return
    if settings.admin_api_key is None or not settings.admin_api_key.get_secret_value():
        raise HTTPException(
            status_code=503,
            detail="admin routes disabled: no ADMIN_API_KEY and not a trusted caller",
        )
    expected = settings.admin_api_key.get_secret_value().encode()
    if not x_admin_key or not hmac.compare_digest(x_admin_key.encode(), expected):
        raise HTTPException(status_code=401, detail="missing or invalid X-Admin-Key")
