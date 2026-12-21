from __future__ import annotations

import base64
import json
from typing import Any

import requests

from .auth import resolve_api_key
from .image_codec import (
    decode_image_bytes_to_rgb_and_mask,
    encode_image_bytes,
    encode_mask_png,
    redact_response_for_display,
    stack_decoded_images,
)
from .types import (
    ClientConfig,
    DecodedImageBatch,
    ImageEditRequest,
    ImageGenerationRequest,
    LoraInfo,
    ModelInfo,
    OpenAIImagesAPIError,
)
from .validation import (
    validate_edit_images_limits,
    validate_guidance_scale,
    validate_loras,
    validate_n,
    validate_steps,
    validate_strength,
)


def _format_form_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


class OpenAIImagesClient:
    """HTTP client for Gufo and OpenAI-compatible Images API endpoints."""

    def __init__(
        self,
        config: ClientConfig,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config
        self._session = session or requests.Session()

    def _build_headers(self, *, content_type_json: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        for k, v in self.config.custom_headers:
            headers[k] = v
        api_key = resolve_api_key(
            self.config.api_key,
            self.config.api_key_env,
            self.config.provider_mode,
        )
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if content_type_json:
            headers["Content-Type"] = "application/json"
        return headers

    def _raise_for_api_error(self, resp: requests.Response, endpoint: str) -> None:
        if resp.status_code < 400:
            return
        text = resp.text or ""
        error_type: str | None = None
        error_code: str | None = None
        detail_msg = text.strip() or resp.reason or "Unknown HTTP error"
        try:
            payload = resp.json()
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                detail_msg = str(err.get("message") or detail_msg)
                error_type = err.get("type") if isinstance(err.get("type"), str) else None
                code_val = err.get("code")
                error_code = str(code_val) if code_val is not None else None
            elif "detail" in payload:
                detail_msg = str(payload["detail"])

        message = f"HTTP {resp.status_code} from {endpoint}: {detail_msg}"
        raise OpenAIImagesAPIError(
            message,
            status_code=resp.status_code,
            endpoint=endpoint,
            error_type=error_type,
            error_code=error_code,
            response_text=text,
        )

    def _download_image_url(self, url: str) -> bytes:
        try:
            resp = self._session.get(url, timeout=self.config.timeout_seconds)
        except requests.RequestException as exc:
            raise OpenAIImagesAPIError(
                f"Failed to download generated image from {url}: {exc}",
                endpoint=url,
            ) from exc
        self._raise_for_api_error(resp, url)
        return resp.content

    def _decode_response_images(
        self, payload: dict[str, Any], endpoint: str
    ) -> DecodedImageBatch:
        data_list = payload.get("data")
        if not isinstance(data_list, list) or not data_list:
            raise OpenAIImagesAPIError(
                f"Response from {endpoint} did not contain a non-empty 'data' array.",
                endpoint=endpoint,
                response_text=redact_response_for_display(payload),
            )

        decoded_items = []
        for idx, item in enumerate(data_list):
            if not isinstance(item, dict):
                raise OpenAIImagesAPIError(
                    f"Response item data[{idx}] from {endpoint} is not an object.",
                    endpoint=endpoint,
                )
            b64_data = item.get("b64_json")
            url_data = item.get("url")
            if isinstance(b64_data, str) and b64_data:
                try:
                    raw_bytes = base64.b64decode(b64_data)
                except Exception as exc:
                    raise OpenAIImagesAPIError(
                        f"Failed to decode base64 image at data[{idx}]: {exc}",
                        endpoint=endpoint,
                    ) from exc
            elif isinstance(url_data, str) and url_data:
                raw_bytes = self._download_image_url(url_data)
            else:
                raise OpenAIImagesAPIError(
                    f"Response item data[{idx}] from {endpoint} contains neither 'b64_json' nor 'url'.",
                    endpoint=endpoint,
                )
            decoded_items.append(decode_image_bytes_to_rgb_and_mask(raw_bytes))

        images_arr, masks_arr = stack_decoded_images(decoded_items)
        return DecodedImageBatch(
            images=images_arr,
            masks=masks_arr,
            raw_response=payload,
        )

    def _parse_json_response(self, resp: requests.Response, endpoint: str) -> Any:
        try:
            return resp.json()
        except ValueError as exc:
            raise OpenAIImagesAPIError(
                f"Invalid JSON response from {endpoint}: {exc}",
                status_code=resp.status_code,
                endpoint=endpoint,
                response_text=resp.text,
            ) from exc

    def _effective_model(self, override: str | None) -> str:
        model = (override or "").strip() or self.config.model.strip()
        if not model:
            raise ValueError("A model name must be specified on the client or via model_override.")
        return model

    def generate(self, request: ImageGenerationRequest) -> tuple[DecodedImageBatch, str]:
        prompt = request.prompt.strip()
        if not prompt:
            raise ValueError("prompt must not be empty.")
        validate_n(request.n)
        validate_steps(request.steps, self.config.provider_mode)
        validate_guidance_scale(request.guidance_scale)
        validate_loras(request.loras)

        model = self._effective_model(request.model)
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": request.size,
            "n": int(request.n),
        }

        if request.background and request.background != "auto":
            body["background"] = request.background
        if request.quality and request.quality != "default":
            body["quality"] = request.quality
        if request.output_format and request.output_format != "default":
            body["output_format"] = request.output_format
        if (
            request.response_format
            and request.response_format != "default"
            and self.config.provider_mode != "gufo"
        ):
            body["response_format"] = request.response_format

        if self.config.provider_mode in ("gufo", "openai_compatible"):
            if request.steps > 0:
                body["steps"] = int(request.steps)
            if request.seed >= 0:
                body["seed"] = int(request.seed)
            neg_prompt = request.negative_prompt.strip()
            if neg_prompt:
                body["negative_prompt"] = neg_prompt
            if request.guidance_scale != 1.0 or neg_prompt:
                body["guidance_scale"] = float(request.guidance_scale)
            if request.loras is not None:
                loras_payload = request.loras.to_api_payload()
                if loras_payload is not None:
                    body["loras"] = loras_payload

        if request.extra_body:
            body.update(request.extra_body)

        endpoint = f"{self.config.normalized_base_url()}/images/generations"
        headers = self._build_headers(content_type_json=True)
        try:
            resp = self._session.post(
                endpoint,
                headers=headers,
                json=body,
                timeout=self.config.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise OpenAIImagesAPIError(
                f"Request to {endpoint} failed: {exc}",
                endpoint=endpoint,
            ) from exc

        self._raise_for_api_error(resp, endpoint)
        payload = self._parse_json_response(resp, endpoint)
        if not isinstance(payload, dict):
            raise OpenAIImagesAPIError(
                f"Expected JSON object from {endpoint}, got {type(payload).__name__}.",
                status_code=resp.status_code,
                endpoint=endpoint,
            )
        batch = self._decode_response_images(payload, endpoint)
        return batch, redact_response_for_display(payload)

    def edit(self, request: ImageEditRequest) -> tuple[DecodedImageBatch, str]:
        prompt = request.prompt.strip()
        if not prompt:
            raise ValueError("prompt must not be empty.")
        if not request.images:
            raise ValueError("At least one input image is required for editing.")
        validate_n(request.n)
        validate_steps(request.steps, self.config.provider_mode)
        validate_strength(request.strength)
        validate_guidance_scale(request.guidance_scale)
        validate_loras(request.loras)

        encoded_meta: list[tuple[bytes, int, int]] = []
        encoded_items: list[tuple[bytes, str, str, int, int]] = []
        for frame in request.images:
            item = encode_image_bytes(frame, request.upload_format)
            encoded_items.append(item)
            encoded_meta.append((item[0], item[3], item[4]))

        validate_edit_images_limits(encoded_meta, self.config.provider_mode)

        use_array_field = (
            self.config.provider_mode == "gufo" or len(encoded_items) > 1
        )
        image_field_name = "image[]" if use_array_field else "image"

        files: list[tuple[str, tuple[str, bytes, str]]] = []
        for idx, (data_bytes, ext, mime, _, _) in enumerate(encoded_items):
            files.append((image_field_name, (f"image_{idx}.{ext}", data_bytes, mime)))

        if request.mask is not None:
            first_w, first_h = encoded_items[0][3], encoded_items[0][4]
            mask_bytes = encode_mask_png(
                request.mask,
                target_size=(first_w, first_h),
                invert_mask=request.invert_mask,
                require_repaint_region=(self.config.provider_mode == "gufo"),
            )
            files.append(("mask", ("mask.png", mask_bytes, "image/png")))

        model = self._effective_model(request.model)
        form_data: dict[str, str] = {
            "model": model,
            "prompt": prompt,
            "size": request.size,
            "n": str(int(request.n)),
        }

        if request.background and request.background != "auto":
            form_data["background"] = request.background
        if request.quality and request.quality != "default":
            form_data["quality"] = request.quality
        if request.output_format and request.output_format != "default":
            form_data["output_format"] = request.output_format
        if (
            request.response_format
            and request.response_format != "default"
            and self.config.provider_mode != "gufo"
        ):
            form_data["response_format"] = request.response_format

        if self.config.provider_mode in ("gufo", "openai_compatible"):
            if request.steps > 0:
                form_data["steps"] = str(int(request.steps))
            if request.seed >= 0:
                form_data["seed"] = str(int(request.seed))
            if request.strength < 1.0:
                form_data["strength"] = str(float(request.strength))
            neg_prompt = request.negative_prompt.strip()
            if neg_prompt:
                form_data["negative_prompt"] = neg_prompt
            if request.guidance_scale != 1.0 or neg_prompt:
                form_data["guidance_scale"] = str(float(request.guidance_scale))
            if request.loras is not None:
                loras_payload = request.loras.to_api_payload()
                if loras_payload is not None:
                    form_data["loras"] = json.dumps(loras_payload, ensure_ascii=False)

        if request.extra_body:
            for k, v in request.extra_body.items():
                form_data[str(k)] = _format_form_value(v)

        endpoint = f"{self.config.normalized_base_url()}/images/edits"
        headers = self._build_headers(content_type_json=False)
        try:
            resp = self._session.post(
                endpoint,
                headers=headers,
                data=form_data,
                files=files,
                timeout=self.config.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise OpenAIImagesAPIError(
                f"Request to {endpoint} failed: {exc}",
                endpoint=endpoint,
            ) from exc

        self._raise_for_api_error(resp, endpoint)
        payload = self._parse_json_response(resp, endpoint)
        if not isinstance(payload, dict):
            raise OpenAIImagesAPIError(
                f"Expected JSON object from {endpoint}, got {type(payload).__name__}.",
                status_code=resp.status_code,
                endpoint=endpoint,
            )
        batch = self._decode_response_images(payload, endpoint)
        return batch, redact_response_for_display(payload)

    def list_models(self) -> tuple[list[ModelInfo], dict[str, Any]]:
        endpoint = f"{self.config.normalized_base_url()}/models"
        headers = self._build_headers(content_type_json=False)
        try:
            resp = self._session.get(
                endpoint,
                headers=headers,
                timeout=self.config.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise OpenAIImagesAPIError(
                f"Request to {endpoint} failed: {exc}",
                endpoint=endpoint,
            ) from exc

        self._raise_for_api_error(resp, endpoint)
        payload = self._parse_json_response(resp, endpoint)
        if not isinstance(payload, dict):
            raise OpenAIImagesAPIError(
                f"Expected JSON object from {endpoint}, got {type(payload).__name__}.",
                status_code=resp.status_code,
                endpoint=endpoint,
            )
        raw_models = payload.get("data", [])
        models: list[ModelInfo] = []
        if isinstance(raw_models, list):
            for entry in raw_models:
                if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                    models.append(
                        ModelInfo(
                            id=entry["id"],
                            owned_by=str(entry.get("owned_by") or ""),
                            raw=entry,
                        )
                    )
        return models, payload

    def list_loras(self) -> tuple[list[LoraInfo], Any]:
        endpoint = f"{self.config.server_root_url()}/sdapi/v1/loras"
        headers = self._build_headers(content_type_json=False)
        try:
            resp = self._session.get(
                endpoint,
                headers=headers,
                timeout=self.config.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise OpenAIImagesAPIError(
                f"Request to {endpoint} failed: {exc}",
                endpoint=endpoint,
            ) from exc

        self._raise_for_api_error(resp, endpoint)
        payload = self._parse_json_response(resp, endpoint)
        raw_items = (
            payload
            if isinstance(payload, list)
            else payload.get("loras", []) if isinstance(payload, dict) else None
        )
        if not isinstance(raw_items, list):
            raise OpenAIImagesAPIError(
                f"Expected JSON list from {endpoint}, got {type(payload).__name__}.",
                status_code=resp.status_code,
                endpoint=endpoint,
            )

        loras: list[LoraInfo] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("alias") or "").strip()
            if not name:
                continue
            default_scale = entry.get("default_scale")
            active_scale = entry.get("active_scale")
            loras.append(
                LoraInfo(
                    name=name,
                    alias=str(entry.get("alias") or name),
                    path=str(entry.get("path") or ""),
                    default_scale=float(default_scale) if default_scale is not None else None,
                    active_scale=float(active_scale) if active_scale is not None else None,
                    raw=entry,
                )
            )
        return loras, payload
