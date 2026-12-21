from __future__ import annotations

from ..core.auth import parse_custom_headers
from ..core.types import ClientConfig, ProviderMode


class OpenAIImagesClientNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": (
                    "STRING",
                    {"default": "http://127.0.0.1:8080/v1", "multiline": False},
                ),
                "model": (
                    "STRING",
                    {"default": "Qwen-Image-2.1", "multiline": False},
                ),
                "provider_mode": (
                    ["gufo", "openai", "openai_compatible"],
                    {"default": "gufo"},
                ),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "timeout_seconds": (
                    "FLOAT",
                    {"default": 300.0, "min": 5.0, "max": 3600.0, "step": 5.0},
                ),
            },
            "optional": {
                "api_key_env": ("STRING", {"default": "", "multiline": False}),
                "custom_headers_json": (
                    "STRING",
                    {"default": "", "multiline": True},
                ),
            },
        }

    RETURN_TYPES = ("OPENAI_IMAGES_CLIENT",)
    RETURN_NAMES = ("client",)
    FUNCTION = "create_client"
    CATEGORY = "OpenAI Images API"

    def create_client(
        self,
        base_url: str,
        model: str,
        provider_mode: ProviderMode,
        api_key: str,
        timeout_seconds: float,
        api_key_env: str = "",
        custom_headers_json: str = "",
    ):
        headers = parse_custom_headers(custom_headers_json)
        config = ClientConfig(
            base_url=base_url,
            model=model.strip(),
            provider_mode=provider_mode,
            api_key=api_key,
            api_key_env=api_key_env,
            timeout_seconds=float(timeout_seconds),
            custom_headers=headers,
        )
        # Fail fast on malformed base_url.
        config.normalized_base_url()
        return (config,)
