from __future__ import annotations

import json
import re
from typing import Any, Sequence

from .types import LoraConfig, ProviderMode

SIZE_PRESETS: list[str] = [
    "auto",
    "1024x1024",
    "1024x1536",
    "1536x1024",
    "1344x768",
    "768x1344",
    "1152x896",
    "896x1152",
    "1280x736",
    "512x512",
    "2048x2048",
    "custom",
]

GUFO_MIN_SIDE = 64
GUFO_MAX_SIDE = 4096
GUFO_SIDE_STEP = 32
GUFO_MAX_PIXELS = 4_500_000

GUFO_MAX_EDIT_IMAGES = 10
GUFO_MAX_EDIT_BYTES = 20 * 1024 * 1024
GUFO_MAX_EDIT_PIXELS = 32_000_000

GUFO_MAX_LORAS = 16
GUFO_LORA_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SIZE_RE = re.compile(r"^(\d+)x(\d+)$")


def _validate_dimensions(width: int, height: int, provider_mode: ProviderMode) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive integers, got {width}x{height}.")

    if provider_mode == "gufo":
        if width < GUFO_MIN_SIDE or height < GUFO_MIN_SIDE:
            raise ValueError(
                f"Gufo requires each side >= {GUFO_MIN_SIDE}px, got {width}x{height}."
            )
        if width > GUFO_MAX_SIDE or height > GUFO_MAX_SIDE:
            raise ValueError(
                f"Gufo requires each side <= {GUFO_MAX_SIDE}px, got {width}x{height}."
            )
        if width % GUFO_SIDE_STEP != 0 or height % GUFO_SIDE_STEP != 0:
            raise ValueError(
                f"Gufo requires width and height to be multiples of {GUFO_SIDE_STEP}, "
                f"got {width}x{height}."
            )
        pixels = width * height
        if pixels > GUFO_MAX_PIXELS:
            raise ValueError(
                f"Gufo requires total output pixels <= {GUFO_MAX_PIXELS:,} (4.5 MP), "
                f"got {width}x{height} ({pixels:,} pixels)."
            )


def resolve_size(
    size_preset: str,
    width: int,
    height: int,
    provider_mode: ProviderMode,
) -> str:
    """Resolve size preset + custom width/height into an API size string."""
    preset = (size_preset or "auto").strip()
    if preset == "auto":
        return "auto"

    if preset == "custom":
        w, h = int(width), int(height)
        _validate_dimensions(w, h, provider_mode)
        return f"{w}x{h}"

    match = _SIZE_RE.match(preset)
    if not match:
        raise ValueError(
            f"Unsupported size preset {preset!r}. Expected 'auto', 'custom', or 'WxH'."
        )
    w, h = int(match.group(1)), int(match.group(2))
    _validate_dimensions(w, h, provider_mode)
    return f"{w}x{h}"


def validate_steps(steps: int, provider_mode: ProviderMode) -> None:
    if steps < 0:
        raise ValueError(f"steps must be >= 0 (0 means server default), got {steps}.")
    if provider_mode == "gufo" and steps != 0 and not (2 <= steps <= 100):
        raise ValueError(
            f"Gufo requires steps to be 0 (omit/default) or between 2 and 100, got {steps}."
        )


def validate_n(n: int) -> None:
    if not (1 <= n <= 10):
        raise ValueError(f"n must be between 1 and 10, got {n}.")


def validate_strength(strength: float) -> None:
    if not (0.01 <= strength <= 1.0):
        raise ValueError(f"strength must be between 0.01 and 1.0, got {strength}.")


def validate_guidance_scale(guidance_scale: float) -> None:
    if not (0.0 <= guidance_scale <= 100.0):
        raise ValueError(
            f"guidance_scale must be between 0.0 and 100.0, got {guidance_scale}."
        )


def validate_lora_spec(name: str, scale: float) -> None:
    if not GUFO_LORA_NAME_RE.match(name):
        raise ValueError(
            f"Invalid Gufo LoRA name {name!r}. "
            "Must be 1-64 characters containing only letters, digits, '_' or '-'."
        )
    if not (-10.0 <= scale <= 10.0):
        raise ValueError(
            f"LoRA scale for {name!r} must be between -10.0 and 10.0, got {scale}."
        )


def validate_loras(lora_config: LoraConfig | None) -> None:
    if lora_config is None:
        return
    if len(lora_config.items) > GUFO_MAX_LORAS:
        raise ValueError(
            f"Gufo supports at most {GUFO_MAX_LORAS} LoRAs per request, "
            f"got {len(lora_config.items)}."
        )
    for spec in lora_config.items:
        validate_lora_spec(spec.name, spec.scale)


def parse_extra_body_json(raw_json: str) -> dict[str, Any]:
    raw = (raw_json or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"extra_body_json is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("extra_body_json must be a JSON object.")
    return parsed


def validate_edit_images_limits(
    encoded_images: Sequence[tuple[bytes, int, int]],
    provider_mode: ProviderMode,
) -> None:
    if not encoded_images:
        raise ValueError("At least one input image is required for editing.")

    count = len(encoded_images)
    if provider_mode == "gufo":
        if count > GUFO_MAX_EDIT_IMAGES:
            raise ValueError(
                f"Gufo accepts at most {GUFO_MAX_EDIT_IMAGES} reference images per edit request, "
                f"got {count}."
            )
        total_bytes = sum(len(data) for data, _, _ in encoded_images)
        if total_bytes > GUFO_MAX_EDIT_BYTES:
            total_mib = total_bytes / (1024 * 1024)
            raise ValueError(
                f"Total uploaded image size ({total_mib:.2f} MiB) exceeds Gufo's 20 MiB limit. "
                "Try switching upload_format to 'jpeg' or resizing reference images."
            )
        total_pixels = sum(w * h for _, w, h in encoded_images)
        if total_pixels > GUFO_MAX_EDIT_PIXELS:
            raise ValueError(
                f"Total input image pixels ({total_pixels:,}) exceed Gufo's "
                f"{GUFO_MAX_EDIT_PIXELS:,} (32 MP) limit. Please downscale one or more images."
            )
