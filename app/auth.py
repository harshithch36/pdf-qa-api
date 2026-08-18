"""
Minimal API-key auth (bonus requirement). If API_KEY is unset in the
environment, auth is disabled — handy for local development. Set API_KEY
to require clients to send it back in the `X-API-Key` header.
"""
from fastapi import Header, HTTPException, status
from typing import Optional

from app.config import settings


async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    if not settings.API_KEY:
        return  # auth disabled
    if x_api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Send it in the 'X-API-Key' header.",
        )
