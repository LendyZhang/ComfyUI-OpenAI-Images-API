from __future__ import annotations

from typing import Literal

from ..core.client import OpenAIImagesClient
from ..core.image_codec import split_image_batch
from ..core.tensor_bridge import to_numpy, to_torch_tensor
from ..core.types import (
    ClientConfig,
    ImageEditRequest,
    LoraConfig,
    ReferenceImageList,
)
from ..core.validation import SIZE_PRESETS, parse_extra_body_json, resolve_size


class OpenAIImagesEditNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "client": ("OPENAI_IMAGES_CLIENT",),
                "image": ("IMAGE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "size_preset": (SIZE_PRESETS, {"default": "auto"}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 32}),
                "n": ("INT", {"default": 1, "min": 1, "max": 10, "step": 1}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 2147483647, "step": 1}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01},
                ),
                "guidance_scale": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1},
                ),
                "background": (["auto", "opaque", "transparent"], {"default": "auto"}),
            },
            "optional": {
                "extra_images": ("OPENAI_IMAGES_REFS",),
                "mask": ("MASK",),
                "invert_mask": ("BOOLEAN", {"default": False}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "loras": ("GUFO_LORAS",),
                "model_override": ("STRING", {"default": "", "multiline": False}),
                "upload_format": (["png", "jpeg"], {"default": "png"}),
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
    FUNCTION = "edit"
    CATEGORY = "OpenAI Images API"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if kwargs.get("seed", 0) == -1:
            return float("nan")
        return 0

    def edit(
        self,
        client: ClientConfig,
        image,
        prompt: str,
        size_preset: str,
        width: int,
        height: int,
        n: int,
        seed: int,
        steps: int,
        strength: float,
        guidance_scale: float,
        background: str,
        extra_images: ReferenceImageList | None = None,
        mask=None,
        invert_mask: bool = False,
        negative_prompt: str = "",
        loras: LoraConfig | None = None,
        model_override: str = "",
        upload_format: Literal["png", "jpeg"] = "png",
        quality: str = "default",
        output_format: str = "default",
        response_format: str = "default",
        extra_body_json: str = "",
    ):
        size = resolve_size(size_preset, width, height, client.provider_mode)
        extra_body = parse_extra_body_json(extra_body_json)

        frames = split_image_batch(to_numpy(image))
        if extra_images is not None:
            frames.extend(extra_images.images)

        mask_np = to_numpy(mask) if mask is not None else None
        request = ImageEditRequest(
            images=frames,
            prompt=prompt,
            model=model_override or None,
            size=size,
            n=n,
            seed=seed,
            steps=steps,
            strength=strength,
            guidance_scale=guidance_scale,
            negative_prompt=negative_prompt,
            background=background,
            mask=mask_np,
            invert_mask=bool(invert_mask),
            loras=loras,
            upload_format=upload_format,
            quality=quality,
            output_format=output_format,
            response_format=response_format,
            extra_body=extra_body,
        )
        api_client = OpenAIImagesClient(client)
        batch, raw_json = api_client.edit(request)
        return (
            to_torch_tensor(batch.images),
            to_torch_tensor(batch.masks),
            raw_json,
        )
