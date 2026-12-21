from __future__ import annotations

import io
import json
import unittest

import numpy as np
from PIL import Image

from core.image_codec import (
    decode_image_bytes_to_rgb_and_mask,
    encode_image_bytes,
    encode_mask_png,
    redact_response_for_display,
    split_image_batch,
    stack_decoded_images,
)
from tests.mock_server import make_png_bytes


class TestImageCodec(unittest.TestCase):
    def test_split_image_batch(self) -> None:
        single = np.zeros((16, 24, 3), dtype=np.float32)
        frames = split_image_batch(single)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].shape, (16, 24, 3))

        batch = np.ones((3, 16, 24, 4), dtype=np.float32)
        frames_b = split_image_batch(batch)
        self.assertEqual(len(frames_b), 3)
        self.assertEqual(frames_b[2].shape, (16, 24, 4))

        with self.assertRaises(ValueError):
            split_image_batch(np.zeros((16, 24), dtype=np.float32))

    def test_encode_image_bytes_png_and_jpeg(self) -> None:
        rgba = np.full((12, 16, 4), 0.5, dtype=np.float32)
        png_bytes, ext, mime, w, h = encode_image_bytes(rgba, "png")
        self.assertEqual((ext, mime, w, h), ("png", "image/png", 16, 12))
        with Image.open(io.BytesIO(png_bytes)) as img:
            self.assertEqual(img.mode, "RGBA")

        jpg_bytes, ext_j, mime_j, w_j, h_j = encode_image_bytes(rgba, "jpeg")
        self.assertEqual((ext_j, mime_j, w_j, h_j), ("jpg", "image/jpeg", 16, 12))
        with Image.open(io.BytesIO(jpg_bytes)) as img:
            self.assertEqual(img.mode, "RGB")

    def test_encode_mask_png_polarity_and_resize(self) -> None:
        # Left half = 1.0 (repaint in ComfyUI), right half = 0.0 (keep)
        mask = np.zeros((16, 32), dtype=np.float32)
        mask[:, :16] = 1.0

        png_bytes = encode_mask_png(
            mask, target_size=(64, 32), invert_mask=False, require_repaint_region=True
        )
        with Image.open(io.BytesIO(png_bytes)) as img:
            self.assertEqual(img.size, (64, 32))
            self.assertEqual(img.mode, "RGBA")
            alpha = np.asarray(img.getchannel("A"), dtype=np.uint8)
            self.assertEqual(int(alpha[16, 4]), 0)
            self.assertEqual(int(alpha[16, 60]), 255)

        # Inverted polarity flips alpha
        inv_bytes = encode_mask_png(
            mask, target_size=(32, 16), invert_mask=True, require_repaint_region=True
        )
        with Image.open(io.BytesIO(inv_bytes)) as img:
            alpha = np.asarray(img.getchannel("A"), dtype=np.uint8)
            self.assertEqual(int(alpha[8, 4]), 255)
            self.assertEqual(int(alpha[8, 28]), 0)

    def test_encode_mask_png_refuses_empty_repaint_when_required(self) -> None:
        empty_mask = np.zeros((32, 32), dtype=np.float32)
        with self.assertRaises(ValueError):
            encode_mask_png(
                empty_mask,
                target_size=(32, 32),
                invert_mask=False,
                require_repaint_region=True,
            )
        # Should succeed when not strictly required
        raw = encode_mask_png(
            empty_mask,
            target_size=(32, 32),
            invert_mask=False,
            require_repaint_region=False,
        )
        self.assertTrue(len(raw) > 0)

    def test_decode_rgb_and_alpha_mask(self) -> None:
        opaque_png = make_png_bytes(16, 12, color=(255, 0, 128), rgba_transparent_corner=False)
        rgb, mask = decode_image_bytes_to_rgb_and_mask(opaque_png)
        self.assertEqual(rgb.shape, (12, 16, 3))
        self.assertEqual(mask.shape, (12, 16))
        self.assertTrue(np.allclose(mask, 0.0))

        rgba_png = make_png_bytes(16, 16, color=(10, 200, 30), rgba_transparent_corner=True)
        rgb_a, mask_a = decode_image_bytes_to_rgb_and_mask(rgba_png)
        self.assertEqual(rgb_a.shape, (16, 16, 3))
        # Transparent corner -> ComfyUI mask 1.0; opaque region -> 0.0
        self.assertAlmostEqual(float(mask_a[0, 0]), 1.0, places=3)
        self.assertAlmostEqual(float(mask_a[15, 15]), 0.0, places=3)

    def test_stack_decoded_images_resizes_mismatched(self) -> None:
        item1 = (np.zeros((16, 20, 3), dtype=np.float32), np.zeros((16, 20), dtype=np.float32))
        item2 = (np.ones((32, 40, 3), dtype=np.float32), np.ones((32, 40), dtype=np.float32))
        images, masks = stack_decoded_images([item1, item2])
        self.assertEqual(images.shape, (2, 16, 20, 3))
        self.assertEqual(masks.shape, (2, 16, 20))

    def test_redact_response_for_display(self) -> None:
        payload = {"data": [{"b64_json": "A" * 5000, "revised_prompt": "hello"}]}
        text = redact_response_for_display(payload)
        parsed = json.loads(text)
        self.assertEqual(parsed["data"][0]["b64_json"], "<b64_json:5000 chars>")
        self.assertEqual(parsed["data"][0]["revised_prompt"], "hello")
        # Original payload untouched
        self.assertEqual(len(payload["data"][0]["b64_json"]), 5000)


if __name__ == "__main__":
    unittest.main()
