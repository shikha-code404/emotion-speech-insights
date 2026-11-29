"""Signed, short-lived copy of a screening result, so a user can share exactly what was scored.

It holds only the scores, bands, date and a random id: never answers. Nothing is stored when it is issued.
The signature stops a client from sharing numbers this server did not compute.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid
from datetime import datetime, timedelta, timezone

from backend.app.config import settings
from backend.app.errors import InvalidShareToken
from backend.app.schemas import SurveyScoreResponse

LIFETIME_S = 24 * 3600
IST = timezone(timedelta(hours=5, minutes=30))  # the date shown to the professional (India)


def _key() -> bytes:
    return hmac.new(settings.SUPABASE_SERVICE_ROLE_KEY.encode(), b"dass21-share-token-v1", hashlib.sha256).digest()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def issue(result: SurveyScoreResponse, now: float | None = None) -> str:
    now = time.time() if now is None else now
    row = {"id": str(uuid.uuid4()), "taken_on": datetime.fromtimestamp(now, IST).date().isoformat()}
    for s in result.subscales:
        row[f"{s.subscale.lower()}_score"] = s.score
        row[f"{s.subscale.lower()}_band"] = s.band
    body = _b64(json.dumps({"row": row, "exp": int(now) + LIFETIME_S}, separators=(",", ":")).encode())
    return f"{body}.{_b64(hmac.new(_key(), body.encode(), hashlib.sha256).digest())}"


def verify(token: str, now: float | None = None) -> dict:
    """Return the result row, or raise InvalidShareToken (tampered, malformed or expired)."""
    try:
        body, signature = token.split(".")
        expected = _b64(hmac.new(_key(), body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(signature.encode(), expected.encode()):
            raise InvalidShareToken()
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        row, expires = payload["row"], payload["exp"]
    except (ValueError, KeyError, TypeError):
        raise InvalidShareToken() from None
    if expires < (time.time() if now is None else now):
        raise InvalidShareToken()
    return row
