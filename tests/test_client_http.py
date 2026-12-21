from __future__ import annotations

import io
import json
import unittest

import numpy as np
from PIL import Image

from core.client import OpenAIImagesClient
from core.types import (
    ClientConfig,
    ImageEditRequest,
    ImageGenerationRequest,
    LoraConfig,
    LoraSpec,
    OpenAIImagesAPIError,
)
from tests.mock_server import GUFO_ONLY_FIELDS, MockImageServer


class TestClientHTTP(unittest.TestCase):
    def test_gufo_generate_omits_defaults_and_supports_extensions(self) -> None:
        with MockImageServer(mode="gufo") as server:
            config = ClientConfig(
                base_url=server.base_url,
                model="Qwen-Image-2.1",
                provider_mode="gufo",
                custom_headers=(("X-Custom", "gufo-test"),),
            )
            client = OpenAIImagesClient(config)

            # steps=0, seed=-1, no loras => omitted
            batch, raw_text = client.generate(
                ImageGenerationRequest(
                    prompt="A teapot",
                    size="1024x1024",
                    steps=0,
                    seed=-1,
                )
            )
            self.assertEqual(batch.images.shape, (1, 64, 64, 3))
            self.assertEqual(batch.masks.shape, (1, 64, 64))
            self.assertIn("<b64_json:", raw_text)

            req1 = server.requests[-1]
            self.assertEqual(req1.headers.get("X-Custom"), "gufo-test")
            assert req1.json_body is not None
            self.assertNotIn("steps", req1.json_body)
            self.assertNotIn("seed", req1.json_body)
            self.assertNotIn("loras", req1.json_body)

            # Explicit Gufo parameters + transparent background + LoRAs
            batch2, _ = client.generate(
                ImageGenerationRequest(
                    prompt="A voxel cottage",
                    size="1024x1024",
                    n=2,
                    seed=7,
                    steps=8,
                    guidance_scale=4.0,
                    negative_prompt="blurry",
                    background="transparent",
                    loras=LoraConfig(items=(LoraSpec("voxel", 0.8), LoraSpec("fix", 1.0))),
                    extra_body={"user": "tester"},
                )
            )
            self.assertEqual(batch2.images.shape, (2, 64, 64, 3))
            self.assertAlmostEqual(float(batch2.masks[0, 0, 0]), 1.0, places=3)
            self.assertAlmostEqual(float(batch2.masks[0, 63, 63]), 0.0, places=3)

            body2 = server.requests[-1].json_body
            assert body2 is not None
            self.assertEqual(body2["steps"], 8)
            self.assertEqual(body2["seed"], 7)
            self.assertEqual(body2["guidance_scale"], 4.0)
            self.assertEqual(body2["negative_prompt"], "blurry")
            self.assertEqual(body2["background"], "transparent")
            self.assertEqual(body2["user"], "tester")
            self.assertEqual(
                body2["loras"],
                [{"name": "voxel", "scale": 0.8}, {"name": "fix", "scale": 1.0}],
            )

            # Explicitly disable server default LoRAs
            client.generate(
                ImageGenerationRequest(
                    prompt="No default lora",
                    loras=LoraConfig(disable_defaults=True),
                )
            )
            assert server.requests[-1].json_body is not None
            self.assertEqual(server.requests[-1].json_body["loras"], [])

    def test_strict_openai_generate_omits_gufo_fields_and_fetches_url(self) -> None:
        with MockImageServer(mode="strict_openai") as server:
            server.return_url_response = True
            config = ClientConfig(
                base_url=server.base_url,
                model="gpt-image-1",
                provider_mode="openai",
                api_key="sk-test-key",
            )
            client = OpenAIImagesClient(config)
            batch, _ = client.generate(
                ImageGenerationRequest(
                    prompt="Blue sky",
                    size="1024x1024",
                    steps=20,
                    seed=123,
                    guidance_scale=3.5,
                    negative_prompt="clouds",
                    response_format="url",
                    loras=LoraConfig(items=(LoraSpec("voxel", 0.5),)),
                )
            )
            self.assertEqual(batch.images.shape, (1, 64, 64, 3))
            gen_req = server.requests[0]
            self.assertEqual(gen_req.headers.get("Authorization"), "Bearer sk-test-key")
            assert gen_req.json_body is not None
            self.assertFalse(GUFO_ONLY_FIELDS.intersection(gen_req.json_body.keys()))
            self.assertEqual(gen_req.json_body.get("response_format"), "url")
            self.assertEqual(server.requests[1].method, "GET")
            self.assertTrue(server.requests[1].path.startswith("/downloads/"))

    def test_gufo_edit_multiref_mask_and_loras(self) -> None:
        with MockImageServer(mode="gufo") as server:
            client = OpenAIImagesClient(
                ClientConfig(base_url=server.base_url, model="Qwen-Image-2.1", provider_mode="gufo")
            )
            img1 = np.full((32, 48, 3), 0.2, dtype=np.float32)
            img2 = np.full((64, 64, 3), 0.8, dtype=np.float32)
            mask = np.zeros((32, 48), dtype=np.float32)
            mask[:16, :24] = 1.0  # repaint top-left quadrant

            batch, _ = client.edit(
                ImageEditRequest(
                    images=[img1, img2],
                    mask=mask,
                    prompt="Place object from second image into top-left of first image",
                    size="auto",
                    steps=12,
                    seed=99,
                    strength=0.65,
                    negative_prompt="artifacts",
                    guidance_scale=3.0,
                    loras=LoraConfig(items=(LoraSpec("voxel", 0.7),)),
                    upload_format="jpeg",
                )
            )
            self.assertEqual(batch.images.shape, (1, 64, 64, 3))
            req = server.requests[-1]
            img_files = [f for f in req.files if f[0] == "image[]"]
            self.assertEqual(len(img_files), 2)
            self.assertEqual(img_files[0][1], "image_0.jpg")
            self.assertEqual(img_files[1][1], "image_1.jpg")
            self.assertEqual(img_files[0][2], "image/jpeg")

            mask_files = [f for f in req.files if f[0] == "mask"]
            self.assertEqual(len(mask_files), 1)
            with Image.open(io.BytesIO(mask_files[0][3])) as mimg:
                self.assertEqual(mimg.size, (48, 32))
                alpha = np.asarray(mimg.getchannel("A"), dtype=np.uint8)
                self.assertEqual(int(alpha[2, 2]), 0)
                self.assertEqual(int(alpha[28, 40]), 255)

            self.assertEqual(req.form_fields["strength"], "0.65")
            self.assertEqual(req.form_fields["steps"], "12")
            self.assertEqual(req.form_fields["seed"], "99")
            self.assertEqual(
                json.loads(req.form_fields["loras"]),
                [{"name": "voxel", "scale": 0.7}],
            )

    def test_strict_openai_edit_image_field_naming(self) -> None:
        with MockImageServer(mode="strict_openai") as server:
            client = OpenAIImagesClient(
                ClientConfig(
                    base_url=server.base_url,
                    model="gpt-image-1",
                    provider_mode="openai",
                    api_key="sk-abc",
                )
            )
            frame = np.zeros((32, 32, 3), dtype=np.float32)

            # Single image uses "image"
            client.edit(ImageEditRequest(images=[frame], prompt="Edit one", strength=0.5, steps=10))
            req_single = server.requests[-1]
            self.assertEqual([f[0] for f in req_single.files], ["image"])
            self.assertFalse(GUFO_ONLY_FIELDS.intersection(req_single.form_fields.keys()))

            # Multiple images use "image[]"
            client.edit(ImageEditRequest(images=[frame, frame], prompt="Edit two"))
            req_multi = server.requests[-1]
            self.assertEqual([f[0] for f in req_multi.files], ["image[]", "image[]"])

    def test_list_models_and_loras(self) -> None:
        with MockImageServer(mode="gufo") as server:
            client = OpenAIImagesClient(
                ClientConfig(base_url=server.base_url, model="Qwen-Image-2.1", provider_mode="gufo")
            )
            models, _ = client.list_models()
            self.assertEqual([m.id for m in models], ["Qwen-Image-2.1", "Qwen-Image-2.1-Turbo"])

            loras, _ = client.list_loras()
            self.assertEqual([l.name for l in loras], ["voxel", "fix"])
            self.assertEqual(loras[1].default_scale, 0.8)
            self.assertEqual(loras[1].active_scale, 0.8)

    def test_api_error_parsing(self) -> None:
        with MockImageServer(mode="gufo") as server:
            server.set_next_error(
                401,
                {
                    "error": {
                        "message": "Invalid authentication token",
                        "type": "invalid_request_error",
                        "code": "invalid_api_key",
                    }
                },
            )
            client = OpenAIImagesClient(
                ClientConfig(base_url=server.base_url, model="Qwen-Image-2.1", provider_mode="gufo")
            )
            with self.assertRaises(OpenAIImagesAPIError) as ctx:
                client.generate(ImageGenerationRequest(prompt="test"))
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertEqual(ctx.exception.error_code, "invalid_api_key")
            self.assertIn("Invalid authentication token", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
