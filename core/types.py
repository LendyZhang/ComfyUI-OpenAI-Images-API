from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import numpy as np

ProviderMode = Literal["gufo", "openai", "openai_compatible"]


class OpenAIImagesAPIError(RuntimeError):
    """Structured error raised for API, validation, or transport failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        endpoint: str = "",
        error_type: str | None = None,
        error_code: str | None = None,
        response_text: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.endpoint = endpoint
        self.error_type = error_type
        self.error_code = error_code
        self.response_text = response_text


@dataclass(frozen=True)
class ClientConfig:
    base_url: str
    model: str
    provider_mode: ProviderMode = "gufo"
    api_key: str = ""
    api_key_env: str = ""
    timeout_seconds: float = 300.0
    custom_headers: tuple[tuple[str, str], ...] = ()

    def normalized_base_url(self) -> str:
        raw = self.base_url.strip()
        if not raw:
            raise ValueError("base_url must not be empty.")
        parsed = urlsplit(raw)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"base_url must be a valid http(s) URL, got: {self.base_url!r}"
            )
        path = parsed.path.rstrip("/")
        if path == "":
            path = "/v1"
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))

    def server_root_url(self) -> str:
        normalized = self.normalized_base_url()
        parsed = urlsplit(normalized)
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3]
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


@dataclass(frozen=True)
class LoraSpec:
    name: str
    scale: float = 1.0


@dataclass(frozen=True)
class LoraConfig:
    items: tuple[LoraSpec, ...] = ()
    disable_defaults: bool = False

    def to_api_payload(self) -> list[dict[str, Any]] | None:
        if self.items:
            return [
                {"name": item.name, "scale": float(item.scale)}
                for item in self.items
            ]
        if self.disable_defaults:
            return []
        return None


@dataclass(frozen=True)
class ReferenceImageList:
    images: tuple[np.ndarray, ...] = ()


@dataclass(frozen=True)
class ImageGenerationRequest:
    prompt: str
    model: str | None = None
    size: str = "auto"
    n: int = 1
    seed: int = -1
    steps: int = 0
    guidance_scale: float = 1.0
    negative_prompt: str = ""
    background: str = "auto"
    loras: LoraConfig | None = None
    quality: str = "default"
    output_format: str = "default"
    response_format: str = "default"
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageEditRequest:
    images: list[np.ndarray]
    prompt: str
    model: str | None = None
    size: str = "auto"
    n: int = 1
    seed: int = -1
    steps: int = 0
    strength: float = 1.0
    guidance_scale: float = 1.0
    negative_prompt: str = ""
    background: str = "auto"
    mask: np.ndarray | None = None
    invert_mask: bool = False
    loras: LoraConfig | None = None
    upload_format: Literal["png", "jpeg"] = "png"
    quality: str = "default"
    output_format: str = "default"
    response_format: str = "default"
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DecodedImageBatch:
    images: np.ndarray  # [N, H, W, 3] float32 in [0, 1]
    masks: np.ndarray  # [N, H, W] float32 in [0, 1], 1.0 = transparent
    raw_response: dict[str, Any]


@dataclass(frozen=True)
class ModelInfo:
    id: str
    owned_by: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LoraInfo:
    name: str
    alias: str = ""
    path: str = ""
    default_scale: float | None = None
    active_scale: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)
