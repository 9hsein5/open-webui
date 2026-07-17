"""Managed Identity / Entra token helper for Azure OpenAI (Cognitive Services).

When the Azure AI resource has local (key) auth disabled — as enforced by
subscription policy in this deployment — Open WebUI must authenticate to Azure
OpenAI with a Microsoft Entra bearer token instead of an ``api-key``.

``DefaultAzureCredential`` automatically uses the container's user-assigned
Managed Identity when ``AZURE_CLIENT_ID`` is set (as it is in the Container App).
Tokens are cached in-process until shortly before expiry.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

log = logging.getLogger(__name__)

# Data-plane scope for Azure AI Services / Azure OpenAI.
AZURE_COGNITIVE_SCOPE = 'https://cognitiveservices.azure.com/.default'

_lock = threading.Lock()
_credential = None
_cache: dict[str, tuple[str, float]] = {}


def get_azure_ad_token(scope: str = AZURE_COGNITIVE_SCOPE) -> Optional[str]:
    """Return a cached Entra access token for *scope*, or ``None`` on failure.

    Uses ``DefaultAzureCredential`` (Managed Identity in Azure). The token is
    cached until 60s before expiry to avoid a credential round-trip per call.
    """
    global _credential

    now = time.time()
    with _lock:
        cached = _cache.get(scope)
        if cached and cached[1] - 60 > now:
            return cached[0]

        try:
            if _credential is None:
                # Imported lazily so environments without azure-identity or
                # without MI configured are unaffected until this is called.
                from azure.identity import DefaultAzureCredential

                _credential = DefaultAzureCredential()

            token = _credential.get_token(scope)
            _cache[scope] = (token.token, token.expires_on)
            return token.token
        except Exception as e:
            log.error(f'Failed to acquire Azure AD token for scope {scope}: {e}')
            return None


def azure_openai_auth_headers(key: str, scope: str = AZURE_COGNITIVE_SCOPE) -> dict:
    """Build auth headers for an Azure OpenAI request.

    If *key* is provided, use ``api-key`` (classic). Otherwise fall back to a
    Managed-Identity Entra bearer token.
    """
    if key:
        return {'api-key': key}
    token = get_azure_ad_token(scope)
    if token:
        return {'Authorization': f'Bearer {token}'}
    return {}
