from __future__ import annotations

import json

from ..core.client import OpenAIImagesClient
from ..core.types import ClientConfig


class OpenAIImagesListModelsNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "client": ("OPENAI_IMAGES_CLIENT",),
                "select_index": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1}),
            },
            "optional": {
                "filter_substring": ("STRING", {"default": "", "multiline": False}),
                "force_refresh": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT")
    RETURN_NAMES = ("selected_model", "models_text", "raw_json", "count")
    FUNCTION = "list_models"
    CATEGORY = "OpenAI Images API/Discovery"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if kwargs.get("force_refresh", True):
            return float("nan")
        return 0

    def list_models(
        self,
        client: ClientConfig,
        select_index: int,
        filter_substring: str = "",
        force_refresh: bool = True,
    ):
        del force_refresh  # Used only by IS_CHANGED.
        api_client = OpenAIImagesClient(client)
        models, payload = api_client.list_models()

        needle = (filter_substring or "").strip().lower()
        if needle:
            models = [m for m in models if needle in m.id.lower()]

        selected = models[select_index].id if 0 <= select_index < len(models) else ""
        models_text = "\n".join(m.id for m in models)
        raw_json = json.dumps(payload, indent=2, ensure_ascii=False)
        return (selected, models_text, raw_json, len(models))


class GufoListLorasNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "client": ("OPENAI_IMAGES_CLIENT",),
                "select_index": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1}),
            },
            "optional": {
                "filter_substring": ("STRING", {"default": "", "multiline": False}),
                "force_refresh": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT")
    RETURN_NAMES = ("selected_lora", "loras_text", "raw_json", "count")
    FUNCTION = "list_loras"
    CATEGORY = "OpenAI Images API/Gufo"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if kwargs.get("force_refresh", True):
            return float("nan")
        return 0

    def list_loras(
        self,
        client: ClientConfig,
        select_index: int,
        filter_substring: str = "",
        force_refresh: bool = True,
    ):
        del force_refresh  # Used only by IS_CHANGED.
        api_client = OpenAIImagesClient(client)
        loras, payload = api_client.list_loras()

        needle = (filter_substring or "").strip().lower()
        if needle:
            loras = [
                lora
                for lora in loras
                if needle in lora.name.lower() or needle in lora.alias.lower()
            ]

        selected = loras[select_index].name if 0 <= select_index < len(loras) else ""
        lines: list[str] = []
        for lora in loras:
            meta_parts: list[str] = []
            if lora.default_scale is not None:
                meta_parts.append(f"default={lora.default_scale}")
            if lora.active_scale is not None:
                meta_parts.append(f"active={lora.active_scale}")
            if meta_parts:
                lines.append(f"{lora.name} ({', '.join(meta_parts)})")
            else:
                lines.append(lora.name)

        loras_text = "\n".join(lines)
        raw_json = json.dumps(payload, indent=2, ensure_ascii=False)
        return (selected, loras_text, raw_json, len(loras))
