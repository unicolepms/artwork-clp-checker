"""
Auth helpers for Azure AI Services (Document Intelligence + Content Understanding).

Both services live under the same data-plane resource and accept either:
  * a subscription key (``Ocp-Apim-Subscription-Key`` header / ``AzureKeyCredential``), or
  * a Microsoft Entra ID bearer token with audience ``https://cognitiveservices.azure.com/.default``.

This module lets the rest of the code stay agnostic: if a key is set in the
environment we use it; otherwise we fall back to ``DefaultAzureCredential``
(supports ``az login``, managed identity, VS Code, env vars, etc.).

Required role for keyless: ``Cognitive Services User`` on the resource (or
``Azure AI Developer`` on the Foundry project).
"""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING

from azure.core.credentials import AzureKeyCredential

if TYPE_CHECKING:
    from azure.core.credentials import TokenCredential


COGNITIVE_SERVICES_SCOPE = "https://cognitiveservices.azure.com/.default"

_token_lock = threading.Lock()
_default_credential: "TokenCredential | None" = None


def _get_default_credential() -> "TokenCredential":
    """Lazy, cached credential.

    When ``AZURE_TENANT_ID`` is set, build a ChainedTokenCredential where each
    inner credential is explicitly bound to that tenant. This is necessary
    because ``DefaultAzureCredential`` constructs ``AzureCliCredential`` /
    ``AzurePowerShellCredential`` without forwarding tenant kwargs, so they
    fall back to the user's *default* CLI subscription (often the wrong
    tenant when the dev is signed in to multiple).

    Without ``AZURE_TENANT_ID`` we fall back to plain ``DefaultAzureCredential``.
    """
    global _default_credential
    with _token_lock:
        if _default_credential is None:
            tenant_id = os.environ.get("AZURE_TENANT_ID") or None
            if tenant_id:
                from azure.identity import (
                    ChainedTokenCredential,
                    EnvironmentCredential,
                    AzureCliCredential,
                    AzurePowerShellCredential,
                    VisualStudioCodeCredential,
                    SharedTokenCacheCredential,
                    InteractiveBrowserCredential,
                )
                creds = []
                # Each credential is constructed with tenant_id so it never
                # asks the wrong tenant for a token.
                try:
                    creds.append(EnvironmentCredential())
                except Exception:
                    pass
                try:
                    creds.append(AzureCliCredential(tenant_id=tenant_id))
                except Exception:
                    pass
                try:
                    creds.append(AzurePowerShellCredential(tenant_id=tenant_id))
                except Exception:
                    pass
                try:
                    creds.append(VisualStudioCodeCredential(tenant_id=tenant_id))
                except Exception:
                    pass
                try:
                    creds.append(SharedTokenCacheCredential(tenant_id=tenant_id))
                except Exception:
                    pass
                try:
                    creds.append(InteractiveBrowserCredential(tenant_id=tenant_id))
                except Exception:
                    pass
                _default_credential = ChainedTokenCredential(*creds)
            else:
                from azure.identity import DefaultAzureCredential
                _default_credential = DefaultAzureCredential(
                    exclude_interactive_browser_credential=False,
                )
    return _default_credential


def get_di_credential():
    """Return a credential suitable for ``DocumentIntelligenceClient``.

    Uses ``AZURE_DI_KEY`` when set, otherwise ``DefaultAzureCredential``.
    Raises :class:`RuntimeError` if ``AZURE_DI_ENDPOINT`` is missing.
    """
    if not os.environ.get("AZURE_DI_ENDPOINT"):
        raise RuntimeError("AZURE_DI_ENDPOINT not set.")
    key = os.environ.get("AZURE_DI_KEY")
    if key:
        return AzureKeyCredential(key)
    return _get_default_credential()


def get_cu_auth_headers() -> dict[str, str]:
    """Return auth headers for raw Content Understanding REST calls.

    Uses ``AZURE_CU_KEY`` when set, otherwise a fresh bearer token from
    ``DefaultAzureCredential``. The token call is cheap because the credential
    caches tokens internally.
    """
    key = os.environ.get("AZURE_CU_KEY")
    if key:
        return {"Ocp-Apim-Subscription-Key": key}
    cred = _get_default_credential()
    token = cred.get_token(COGNITIVE_SERVICES_SCOPE)
    return {"Authorization": f"Bearer {token.token}"}


def cu_auth_mode() -> str:
    """Return ``"key"`` or ``"entra"`` depending on which path is active."""
    return "key" if os.environ.get("AZURE_CU_KEY") else "entra"


def di_auth_mode() -> str:
    return "key" if os.environ.get("AZURE_DI_KEY") else "entra"
