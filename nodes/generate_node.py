from __future__ import annotations

from ..core.client import OpenAIImagesClient
from ..core.tensor_bridge import to_torch_tensor
from ..core.types import ClientConfig, ImageGenerationRequest, LoraConfig
from ..core.validation import SIZE_PRESETS, parse_extra_body_json, resolve_size


class OpenAIImagesGenerateNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "client": ("OPENAI_IMAGES_CLIENT",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "size_preset": (SIZE_PRESETS, {"default": "auto"}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 32}),
                "n": ("INT", {"default": 1, "min": 1, "max": 10, "step": 1}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 2147483647, "step": 1}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
                "guidance_scale": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1},
                ),
                "background": (["auto", "opaque", "transparent"], {"default": "auto"}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "loras": ("GUFO_LORAS",),
                "model_override": ("STRING", {"default": "", "multiline": False}),
                "quality": (
                    ["default", "auto", "low", "medium", "high", "standard", "hd"],
                    {"default": "default"},
                ),
                "output_format": (
                    ["default", "png", "jpeg", "webp"],
                    {"default": "default"},
                ),
                "response_format": (
                    ["default", "b64_json", "url"],
                    {"default": "default"},
                ),
                "extra_body_json": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("images", "alpha_mask", "raw_response_json")
    FUNCTION = "generate"
    CATEGORY = "OpenAI Images API"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if kwargs.get("seed", 0) == -1:
            return float("nan")
        return 0

    def generate(
        self,
        client: ClientConfig,
        prompt: str,
        size_preset: str,
        width: int,
        height: int,
        n: int,
        seed: int,
        steps: int,
        guidance_scale: float,
        background: str,
        negative_prompt: str = "",
        loras: LoraConfig | None = None,
        model_override: str = "",
        quality: str = "default",
        output_format: str = "default",
        response_format: str = "default",
        extra_body_json: str = "",
    ):
        size = resolve_size(size_preset, width, height, client.provider_mode)
        extra_body = parse_extra_body_json(extra_body_json)
        request = ImageGenerationRequest(
            prompt=prompt,
            model=model_override or None,
            size=size,
            n=n,
            seed=seed,
            steps=steps,
            guidance_scale=guidance_scale,
            negative_prompt=negative_prompt,
            background=background,
            loras=loras,
            quality=quality,
            output_format=output_format,
            response_format=response_format,
            extra_body=extra_body,
        )
        api_client = OpenAIImagesClient(client)
        batch, raw_json = api_client.generate(request)
        return (
            to_torch_tensor(batch.images),
            to_torch_tensor(batch.masks),
            raw_json,
        )
