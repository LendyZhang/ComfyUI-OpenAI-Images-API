from __future__ import annotations

import copy
import io
import json
from typing import Any, Literal, Sequence

import numpy as np
from PIL import Image, ImageOps


def split_image_batch(image_np: np.ndarray) -> list[np.ndarray]:
    """Split a [B, H, W, C] or [H, W, C] float array into individual [H, W, C] frames."""
    arr = np.asarray(image_np, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[2] not in (3, 4):
            raise ValueError(
                f"Expected image with 3 (RGB) or 4 (RGBA) channels, got shape {arr.shape}."
            )
        return [arr]
    if arr.ndim == 4:
        if arr.shape[3] not in (3, 4):
            raise ValueError(
                f"Expected image batch with 3 (RGB) or 4 (RGBA) channels, got shape {arr.shape}."
            )
        return [arr[i] for i in range(arr.shape[0])]
    raise ValueError(
        f"Expected image array with shape [H, W, C] or [B, H, W, C], got shape {arr.shape}."
    )


def _float_frame_to_uint8(frame_np: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(frame_np, 0.0, 1.0) * 255.0).astype(np.uint8)


def encode_image_bytes(
    frame_np: np.ndarray,
    upload_format: Literal["png", "jpeg"] = "png",
) -> tuple[bytes, str, str, int, int]:
    """Encode a single [H, W, C] float32 image frame into PNG or JPEG bytes."""
    arr = np.asarray(frame_np, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(
            f"Expected single image frame [H, W, 3/4], got shape {arr.shape}."
        )
    u8 = _float_frame_to_uint8(arr)
    mode = "RGBA" if u8.shape[2] == 4 else "RGB"
    img = Image.fromarray(u8, mode=mode)
    width, height = img.size

    buf = io.BytesIO()
    fmt = upload_format.lower()
    if fmt == "png":
        img.save(buf, format="PNG")
        return buf.getvalue(), "png", "image/png", width, height
    if fmt == "jpeg":
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(buf, format="JPEG", quality=95)
        return buf.getvalue(), "jpg", "image/jpeg", width, height
    raise ValueError(f"Unsupported upload_format: {upload_format!r}. Expected 'png' or 'jpeg'.")


def _extract_2d_mask(mask_np: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask_np, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[:, :, 0]
        return arr[0]
    if arr.ndim == 4:
        if arr.shape[1] == 1:
            return arr[0, 0]
        if arr.shape[3] == 1:
            return arr[0, :, :, 0]
        return arr[0, :, :, 0]
    raise ValueError(
        f"Expected mask array with shape [H, W] or [B, H, W], got shape {arr.shape}."
    )


def encode_mask_png(
    mask_np: np.ndarray,
    target_size: tuple[int, int],
    invert_mask: bool = False,
    require_repaint_region: bool = False,
) -> bytes:
    """Convert a ComfyUI MASK (1.0 = repaint, 0.0 = keep) into an OpenAI/Gufo alpha PNG.

    In OpenAI and Gufo /v1/images/edits, transparent pixels (alpha < 128 in Gufo)
    indicate areas to repaint, while opaque pixels (alpha = 255) are preserved.
    """
    mask_2d = _extract_2d_mask(mask_np)
    alpha_f = np.clip(mask_2d, 0.0, 1.0) if invert_mask else np.clip(1.0 - mask_2d, 0.0, 1.0)
    alpha_u8 = np.rint(alpha_f * 255.0).astype(np.uint8)

    alpha_img = Image.fromarray(alpha_u8, mode="L")
    target_w, target_h = target_size
    if alpha_img.size != (target_w, target_h):
        alpha_img = alpha_img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        alpha_u8 = np.asarray(alpha_img, dtype=np.uint8)

    if require_repaint_region and not np.any(alpha_u8 < 128):
        raise ValueError(
            "Mask contains no repaint region (no pixels with alpha < 128). "
            "Paint a masked area or toggle invert_mask."
        )

    rgba = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha_u8
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def decode_image_bytes_to_rgb_and_mask(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode encoded image bytes into ([H, W, 3] RGB float32, [H, W] alpha mask float32).

    Follows ComfyUI LoadImage convention: mask = 1.0 - alpha (transparent = 1.0, opaque = 0.0).
    """
    with Image.open(io.BytesIO(data)) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if "A" in img.getbands():
            alpha = np.asarray(img.getchannel("A"), dtype=np.float32) / 255.0
            mask = np.clip(1.0 - alpha, 0.0, 1.0)
        else:
            mask = np.zeros((img.height, img.width), dtype=np.float32)
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return rgb, mask


def stack_decoded_images(
    items: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Stack decoded (rgb, mask) tuples into ([N, H, W, 3], [N, H, W]) float32 batches."""
    if not items:
        raise ValueError("Cannot stack an empty list of images.")

    target_h, target_w = items[0][0].shape[:2]
    rgbs: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    for rgb, mask in items:
        if rgb.shape[:2] != (target_h, target_w):
            rgb_u8 = _float_frame_to_uint8(rgb)
            rgb_img = Image.fromarray(rgb_u8, mode="RGB").resize(
                (target_w, target_h), resample=Image.Resampling.LANCZOS
            )
            rgb = np.asarray(rgb_img, dtype=np.float32) / 255.0

            mask_u8 = _float_frame_to_uint8(mask)
            mask_img = Image.fromarray(mask_u8, mode="L").resize(
                (target_w, target_h), resample=Image.Resampling.LANCZOS
            )
            mask = np.asarray(mask_img, dtype=np.float32) / 255.0
        rgbs.append(np.ascontiguousarray(rgb, dtype=np.float32))
        masks.append(np.ascontiguousarray(mask, dtype=np.float32))

    return np.stack(rgbs, axis=0), np.stack(masks, axis=0)


def _redact_node(node: Any) -> Any:
    if isinstance(node, dict):
        redacted: dict[str, Any] = {}
        for k, v in node.items():
            if k == "b64_json" and isinstance(v, str):
                redacted[k] = f"<b64_json:{len(v)} chars>"
            else:
                redacted[k] = _redact_node(v)
        return redacted
    if isinstance(node, list):
        return [_redact_node(item) for item in node]
    if isinstance(node, str) and len(node) > 512:
        return f"<truncated:{len(node)} chars>"
    return node


def redact_response_for_display(payload: Any) -> str:
    """Format JSON response for UI display while replacing large base64 payloads."""
    cleaned = _redact_node(copy.deepcopy(payload))
    return json.dumps(cleaned, indent=2, ensure_ascii=False)
