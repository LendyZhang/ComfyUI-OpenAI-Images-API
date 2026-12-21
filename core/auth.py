from __future__ import annotations

import json
import os
import re
from typing import Mapping

from .types import ProviderMode

_ENV_REF_SIMPLE_RE = re.compile(r"^\$([A-Za-z_][A-Za-z0-9_]*)$")
_ENV_REF_BRACED_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def resolve_api_key(
    api_key: str,
    api_key_env: str,
    provider_mode: ProviderMode,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve API key from literal value, $ENV_VAR reference, or fallback env vars."""
    env = os.environ if environ is None else environ
    key = (api_key or "").strip()
    key_env = (api_key_env or "").strip()

    if key:
        match = _ENV_REF_SIMPLE_RE.match(key) or _ENV_REF_BRACED_RE.match(key)
        if match:
            var_name = match.group(1)
            val = (env.get(var_name) or "").strip()
            if not val:
                raise ValueError(
                    f"API key references environment variable '{var_name}', "
                    "which is not set or empty."
                )
            return val
        return key

    if key_env:
        val = (env.get(key_env) or "").strip()
        if not val:
            raise ValueError(
                f"Configured api_key_env '{key_env}' is not set or empty."
            )
        return val

    fallback_vars = (
        ("GUFO_API_KEY", "OPENAI_API_KEY")
        if provider_mode == "gufo"
        else ("OPENAI_API_KEY",)
    )
    for var_name in fallback_vars:
        val = (env.get(var_name) or "").strip()
        if val:
            return val

    if provider_mode == "openai":
        raise ValueError(
            "OpenAI mode requires an API key. Provide api_key (or '$OPENAI_API_KEY'), "
            "set api_key_env, or export the OPENAI_API_KEY environment variable."
        )

    return None


def parse_custom_headers(headers_json: str) -> tuple[tuple[str, str], ...]:
    """Parse optional JSON object of HTTP header key/value string pairs."""
    raw = (headers_json or "").strip()
    if not raw:
        return ()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"custom_headers_json is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            "custom_headers_json must be a JSON object mapping header names to strings."
        )

    headers: list[tuple[str, str]] = []
    for k, v in parsed.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(
                f"Header name must be a non-empty string, got: {k!r}"
            )
        if not isinstance(v, str):
            raise ValueError(
                f"Header value for {k!r} must be a string, got {type(v).__name__}."
            )
        headers.append((k.strip(), v))

    return tuple(headers)
