"""Admin key check for upload endpoints. AI-written plumbing."""

import hmac

from fastapi import Depends, Header, HTTPException

from app.api.dependencies import get_settings
from app.core.config import Settings


def require_admin(
    x_admin_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    if settings.admin_api_key is None or not settings.admin_api_key.get_secret_value():
        raise HTTPException(status_code=503, detail="uploads disabled: ADMIN_API_KEY not set")
    expected = settings.admin_api_key.get_secret_value().encode()
    if not x_admin_key or not hmac.compare_digest(x_admin_key.encode(), expected):
        raise HTTPException(status_code=401, detail="missing or invalid X-Admin-Key")
