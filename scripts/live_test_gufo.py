#!/usr/bin/env python3
"""Standalone CLI smoke test against a live Gufo image server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.client import OpenAIImagesClient
from core.types import ClientConfig, ImageEditRequest, ImageGenerationRequest


def _save_first_output(images: np.ndarray, masks: np.ndarray, path: Path) -> None:
    rgb_u8 = np.rint(np.clip(images[0], 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha_u8 = np.rint(np.clip(1.0 - masks[0], 0.0, 1.0) * 255.0).astype(np.uint8)
    if np.any(alpha_u8 < 255):
        rgba = np.dstack((rgb_u8, alpha_u8))
        Image.fromarray(rgba, mode="RGBA").save(path)
    else:
        Image.fromarray(rgb_u8, mode="RGB").save(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smoke test a running Gufo image server using OpenAIImagesClient."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="Gufo base URL (default: http://127.0.0.1:8080/v1)",
    )
    parser.add_argument(
        "--model",
        default="Qwen-Image-2.1",
        help="Served model name (default: Qwen-Image-2.1)",
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="Optional API key or $ENV_VAR reference",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/live_test",
        help="Directory to write generated smoke-test PNGs",
    )
    parser.add_argument(
        "--size",
        default="512x512",
        help="Size for smoke-test generation (default: 512x512)",
    )
    parser.add_argument(
        "--skip-edit",
        action="store_true",
        help="Skip the /v1/images/edits mask & reference test",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = ClientConfig(
        base_url=args.base_url,
        model=args.model,
        provider_mode="gufo",
        api_key=args.api_key,
    )
    client = OpenAIImagesClient(config)

    print(f"[1/4] GET {config.normalized_base_url()}/models")
    models, _ = client.list_models()
    print(f"      Found {len(models)} model(s): {[m.id for m in models]}")

    print(f"[2/4] GET {config.server_root_url()}/sdapi/v1/loras")
    try:
        loras, _ = client.list_loras()
        print(f"      Found {len(loras)} LoRA(s): {[l.name for l in loras]}")
    except Exception as exc:
        print(f"      Skipped/failed LoRA listing: {exc}")

    print(f"[3/4] POST {config.normalized_base_url()}/images/generations ({args.size})")
    gen_batch, gen_meta = client.generate(
        ImageGenerationRequest(
            prompt="A red ceramic teapot on a wooden table, soft daylight",
            size=args.size,
            seed=42,
        )
    )
    gen_path = out_dir / "live_generate.png"
    _save_first_output(gen_batch.images, gen_batch.masks, gen_path)
    print(f"      Saved {gen_path} ({gen_batch.images.shape})")
    print(f"      Response metadata: {gen_meta[:240]}")

    if not args.skip_edit:
        print(f"[4/4] POST {config.normalized_base_url()}/images/edits (with center mask)")
        h, w = gen_batch.images.shape[1], gen_batch.images.shape[2]
        mask = np.zeros((h, w), dtype=np.float32)
        mask[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 1.0
        edit_batch, _ = client.edit(
            ImageEditRequest(
                images=[gen_batch.images[0]],
                mask=mask,
                prompt="Replace the masked area with a small green succulent plant",
                size=args.size,
                seed=42,
                strength=1.0,
            )
        )
        edit_path = out_dir / "live_edit_inpaint.png"
        _save_first_output(edit_batch.images, edit_batch.masks, edit_path)
        print(f"      Saved {edit_path} ({edit_batch.images.shape})")
    else:
        print("[4/4] Skipped edit test (--skip-edit).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
