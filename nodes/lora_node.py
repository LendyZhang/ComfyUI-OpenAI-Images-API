from __future__ import annotations

import json

from ..core.types import LoraConfig, LoraSpec
from ..core.validation import validate_loras


class GufoLoraStackNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_name": ("STRING", {"default": "", "multiline": False}),
                "scale": (
                    "FLOAT",
                    {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05},
                ),
                "enabled": ("BOOLEAN", {"default": True}),
                "disable_server_defaults": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "prev_loras": ("GUFO_LORAS",),
            },
        }

    RETURN_TYPES = ("GUFO_LORAS", "STRING")
    RETURN_NAMES = ("loras", "loras_json")
    FUNCTION = "stack"
    CATEGORY = "OpenAI Images API/Gufo"

    def stack(
        self,
        lora_name: str,
        scale: float,
        enabled: bool,
        disable_server_defaults: bool,
        prev_loras: LoraConfig | None = None,
    ):
        items: list[LoraSpec] = list(prev_loras.items) if prev_loras is not None else []
        disable_defaults = bool(disable_server_defaults) or (
            prev_loras is not None and prev_loras.disable_defaults
        )

        cleaned_name = (lora_name or "").strip()
        if enabled and cleaned_name:
            items.append(LoraSpec(name=cleaned_name, scale=float(scale)))

        config = LoraConfig(items=tuple(items), disable_defaults=disable_defaults)
        validate_loras(config)

        payload = config.to_api_payload()
        loras_json = json.dumps(payload, ensure_ascii=False) if payload is not None else ""
        return (config, loras_json)
