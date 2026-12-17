"""Checking a token saved for the model hub (D182, D184): who it belongs to and whether it can write —
asked of the hub's own HTTP API, never a command line, and never written down with the token.
"""

from __future__ import annotations

from typing import Any

import httpx


class RelayFailed(Exception):
    """The hub refused, said in its words — never with the token."""


def _said(response: httpx.Response) -> str:
    try:
        body = response.json()
        said = body.get("error") or body.get("message") or body
    except ValueError:
        said = response.text
    return f"{response.status_code}: {str(said)[:300]}"


async def whoami(client: httpx.AsyncClient, token: str) -> dict[str, Any]:
    """Who a token is, and whether it may write — asked of the hub, spending nothing."""
    response = await client.get("/api/whoami-v2", headers={"Authorization": f"Bearer {token}"})
    if response.status_code != 200:
        raise RelayFailed(f"the hub refused the token ({_said(response)})")
    body = response.json()
    token = (body.get("auth") or {}).get("accessToken") or {}
    role = token.get("role")
    # A fine-grained token says what it may do per repository and globally: one that may write
    # anywhere is never taken for the read-only token a rented machine is given (D184).
    granted = token.get("fineGrained") or {}
    permissions = [p for scope in (granted.get("scoped") or []) if isinstance(scope, dict)
                   for p in (scope.get("permissions") or [])] + list(granted.get("global") or [])
    can_write = role == "write" or any(isinstance(p, str) and "write" in p.lower() for p in permissions)
    return {"user": body.get("name"), "role": role, "can_write": can_write}
