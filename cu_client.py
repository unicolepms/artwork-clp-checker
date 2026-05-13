"""
Minimal REST client for Azure AI Content Understanding.

Two operations:
  * :func:`ensure_analyzer` — idempotently create an analyzer from a schema.
  * :func:`analyze` — submit a file and poll until the analysis result is ready.

Auth: delegated to :mod:`azure_auth`. Uses ``AZURE_CU_KEY`` when set, otherwise
``DefaultAzureCredential`` (Microsoft Entra ID — works with ``az login``,
managed identity, VS Code sign-in, env vars, etc.).
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

from azure_auth import get_cu_auth_headers


DEFAULT_API_VERSION = "2024-12-01-preview"
_POLL_INTERVAL_S = 1.5
_POLL_TIMEOUT_S = 120


class ContentUnderstandingError(RuntimeError):
    """Raised when CU returns an error or polling times out."""


def _api_version() -> str:
    return os.environ.get("AZURE_CU_API_VERSION", DEFAULT_API_VERSION)


def _headers(content_type: str | None = None) -> dict[str, str]:
    h = dict(get_cu_auth_headers())
    if content_type:
        h["Content-Type"] = content_type
    return h


def ensure_analyzer(endpoint: str, analyzer_id: str,
                    schema: dict[str, Any]) -> dict[str, Any]:
    """GET the analyzer; PUT it from *schema* on 404. Returns the analyzer JSON.

    The PUT operation is asynchronous on the service; we poll the
    Operation-Location until the analyzer reaches a terminal state.
    """
    base = endpoint.rstrip("/")
    api_version = _api_version()
    url = (f"{base}/contentunderstanding/analyzers/{analyzer_id}"
           f"?api-version={api_version}")

    r = requests.get(url, headers=_headers(), timeout=30)
    if r.status_code == 200:
        return r.json()
    if r.status_code != 404:
        raise ContentUnderstandingError(
            f"GET analyzer failed: {r.status_code} {r.text[:300]}")

    r = requests.put(url, headers=_headers("application/json"),
                     json=schema, timeout=60)
    if r.status_code not in (200, 201, 202):
        raise ContentUnderstandingError(
            f"PUT analyzer failed: {r.status_code} {r.text[:2000]}")

    op_loc = r.headers.get("Operation-Location") or r.headers.get("operation-location")
    if op_loc:
        _poll_until_done(op_loc)

    final = requests.get(url, headers=_headers(), timeout=30)
    if final.status_code != 200:
        raise ContentUnderstandingError(
            f"Analyzer not ready after PUT: {final.status_code} {final.text[:300]}")
    return final.json()


def analyze(endpoint: str, analyzer_id: str,
            file_path: str) -> dict[str, Any]:
    """Submit *file_path* to the analyzer and return the parsed result."""
    base = endpoint.rstrip("/")
    api_version = _api_version()
    url = (f"{base}/contentunderstanding/analyzers/{analyzer_id}:analyze"
           f"?api-version={api_version}")

    suffix = os.path.splitext(file_path)[1].lower()
    content_type = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".tiff": "image/tiff",
        ".bmp": "image/bmp",
    }.get(suffix, "application/octet-stream")

    with open(file_path, "rb") as f:
        body = f.read()

    r = requests.post(url, headers=_headers(content_type),
                      data=body, timeout=60)
    if r.status_code not in (200, 202):
        raise ContentUnderstandingError(
            f"POST :analyze failed: {r.status_code} {r.text[:300]}")

    if r.status_code == 200:
        return r.json()

    op_loc = r.headers.get("Operation-Location") or r.headers.get("operation-location")
    if not op_loc:
        raise ContentUnderstandingError(
            "POST :analyze returned 202 without Operation-Location header.")
    return _poll_until_done(op_loc)


def _poll_until_done(op_loc: str) -> dict[str, Any]:
    deadline = time.monotonic() + _POLL_TIMEOUT_S
    while True:
        r = requests.get(op_loc, headers=_headers(), timeout=30)
        if r.status_code != 200:
            raise ContentUnderstandingError(
                f"Polling failed: {r.status_code} {r.text[:300]}")
        body = r.json()
        status = (body.get("status") or "").lower()
        if status in ("succeeded", "ready"):
            return body
        if status in ("failed", "canceled", "cancelled"):
            raise ContentUnderstandingError(
                f"Operation {status}: {body.get('error') or body}")
        if time.monotonic() >= deadline:
            raise ContentUnderstandingError(
                f"Polling timed out after {_POLL_TIMEOUT_S}s (last status={status!r})")
        time.sleep(_POLL_INTERVAL_S)
