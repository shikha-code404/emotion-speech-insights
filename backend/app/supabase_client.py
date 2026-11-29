"""Small client for the Supabase Auth and REST APIs.

Calls made on behalf of a user carry that user's token, so Row Level Security applies to them in the database
as well as the checks in accounts.py. The service role is used only where the database deliberately gives users
no permission (saving a shared result, deleting an account).

Nothing here logs tokens, keys, request bodies or response bodies.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

from backend.app.config import settings
from backend.app.errors import AccountsUnavailable, AlreadyShared, LoginRequired, NotAllowed

# httpx logs request URLs at INFO level; keep it quiet even if the app's log level is raised.
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

_http = httpx.Client(timeout=15)

SERVICE = object()  # marker: act as the service role


def _headers(token: Any, prefer: str = "") -> dict[str, str]:
    key = settings.SUPABASE_SERVICE_ROLE_KEY if token is SERVICE else settings.SUPABASE_ANON_KEY
    bearer = key if token is SERVICE or token is None else token
    headers = {"apikey": key, "Authorization": f"Bearer {bearer}"}
    if prefer:
        headers["Prefer"] = prefer
    return headers


def _send(method: str, path: str, token: Any, prefer: str = "", **kwargs) -> httpx.Response:
    try:
        response = _http.request(method, f"{settings.SUPABASE_URL}{path}", headers=_headers(token, prefer), **kwargs)
    except httpx.HTTPError:
        raise AccountsUnavailable() from None
    if response.status_code < 300:
        return response
    # Map to our own errors. Upstream messages can echo submitted values, so they are discarded.
    try:
        code = str(response.json().get("code", ""))
    except (ValueError, AttributeError):
        code = ""
    if code == "42501" or response.status_code == 403:
        raise NotAllowed()
    if response.status_code == 401:
        raise LoginRequired()
    if code == "23505":
        raise AlreadyShared()
    raise _Upstream(response.status_code, code)


class _Upstream(AccountsUnavailable):
    def __init__(self, upstream_status: int, code: str) -> None:
        super().__init__()
        self.upstream_status, self.code = upstream_status, code


def get_user(token: str) -> dict:
    """The account behind an access token, verified by Supabase Auth."""
    try:
        return _send("GET", "/auth/v1/user", token).json()
    except (NotAllowed, _Upstream) as e:
        if isinstance(e, _Upstream) and e.upstream_status >= 500:
            raise
        raise LoginRequired() from None


def select(table: str, token: Any, columns: str, order: str = "", **filters: str) -> list[dict]:
    params = {"select": columns, **filters}
    if order:
        params["order"] = order
    return _send("GET", f"/rest/v1/{table}", token, params=params).json()


def insert(table: str, token: Any, row: dict, returning: str = "", ignore_duplicates: bool = False) -> list[dict]:
    prefer = ["return=representation" if returning else "return=minimal"]
    if ignore_duplicates:
        prefer.append("resolution=ignore-duplicates")
    response = _send("POST", f"/rest/v1/{table}", token, prefer=",".join(prefer), json=row,
                     params={"select": returning} if returning else None)
    return response.json() if returning else []


def update(table: str, token: Any, values: dict, returning: str, **filters: str) -> list[dict]:
    return _send("PATCH", f"/rest/v1/{table}", token, prefer="return=representation", json=values,
                 params={"select": returning, **filters}).json()


def rpc(function: str, token: str, args: dict) -> Optional[str]:
    """Call a database function. Returns None on success, or the database error code."""
    try:
        _send("POST", f"/rest/v1/rpc/{function}", token, json=args)
    except _Upstream as e:
        if e.code:
            return e.code
        raise
    return None


def delete_user(user_id: str) -> None:
    _send("DELETE", f"/auth/v1/admin/users/{user_id}", SERVICE)


def in_list(values) -> str:
    return f"in.({','.join(values)})"
