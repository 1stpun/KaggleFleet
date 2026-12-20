"""Conservative classification of Kaggle CLI authentication probes.

A failed command is not, by itself, proof that credentials were revoked.  In
particular, Kaggle CLI may print generic setup instructions (including words
such as ``token`` or ``credentials``) for failures that are not definitive.
"""

from __future__ import annotations


_TRANSIENT = (
    "timed out", "timeout", "connection", "temporary failure", "name resolution",
    "max retries", "network is unreachable", "too many requests", "rate limit",
    "429", "500 ", "502", "503", "504", "service unavailable", "bad gateway",
    "authentication required", "please run `kaggle auth login`",
    "save the token to ~/.kaggle/access_token",
)

_DEFINITIVE_AUTH_REJECTIONS = (
    "401 client error", "401 unauthorized",
    "unauthorized", "unauthenticated", "invalid_grant",
    "invalid credentials", "credentials are invalid", "invalid token",
    "token is invalid", "refresh token revoked", "refresh token has been revoked",
    "authentication failed",
)


def classify_auth_probe(returncode: int, output: str | None) -> str:
    """Return ``valid``, ``invalid`` or ``unknown`` for a Kaggle CLI probe.

    ``invalid`` is deliberately reserved for explicit authentication rejection.
    Generic credential/setup messages and non-specific command failures remain
    ``unknown`` so that they cannot disable an account or trigger a token alert.
    """
    if returncode == 0:
        return "valid"

    lower = (output or "").casefold()
    if any(marker in lower for marker in _TRANSIENT):
        return "unknown"
    if any(marker in lower for marker in _DEFINITIVE_AUTH_REJECTIONS):
        return "invalid"
    return "unknown"
