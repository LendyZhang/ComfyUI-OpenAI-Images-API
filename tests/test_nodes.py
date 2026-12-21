from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.mock_server import MockImageServer

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_NAME = "_comfyui_openai_images_api_testpkg"


class _FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self._arr = np.asarray(array, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


def _make_fake_torch() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.from_numpy = lambda arr: _FakeTensor(arr)
    return mod


def _load_root_package() -> types.ModuleType:
    if PKG_NAME in sys.modules:
        return sys.modules[PKG_NAME]
    init_path = REPO_ROOT / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        init_path,
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = module
    spec.loader.exec_module(module)
    return module


def _count_widget_inputs(node_cls: type) -> int:
    input_types = node_cls.INPUT_TYPES()
    widget_types = {"STRING", "INT", "FLOAT", "BOOLEAN"}
    count = 0
    for section in ("required", "optional"):
        for _, spec in input_types.get(section, {}).items():
            first = spec[0]
            if isinstance(first, list) or first in widget_types:
                count += 1
    return count


class TestComfyUINodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pkg = _load_root_package()
        cls.mappings = cls.pkg.NODE_CLASS_MAPPINGS
        cls.display_names = cls.pkg.NODE_DISPLAY_NAME_MAPPINGS

    def test_node_registry_and_schema(self) -> None:
        expected = {
            "OpenAIImagesClientNode",
            "OpenAIImagesGenerateNode",
            "OpenAIImagesEditNode",
            "OpenAIImagesReferenceListNode",
            "GufoLoraStackNode",
            "OpenAIImagesListModelsNode",
            "GufoListLorasNode",
        }
        self.assertEqual(set(self.mappings.keys()), expected)
        self.assertEqual(set(self.display_names.keys()), expected)

        for name, node_cls in self.mappings.items():
            schema = node_cls.INPUT_TYPES()
            self.assertIn("required", schema, msg=f"{name} missing required")
            self.assertTrue(hasattr(node_cls, "RETURN_TYPES"))
            self.assertTrue(hasattr(node_cls, "RETURN_NAMES"))
            self.assertEqual(len(node_cls.RETURN_TYPES), len(node_cls.RETURN_NAMES))
            self.assertTrue(hasattr(node_cls, "FUNCTION"))
            self.assertTrue(hasattr(node_cls, node_cls.FUNCTION))
            self.assertTrue(hasattr(node_cls, "CATEGORY"))

    def test_is_changed_semantics(self) -> None:
        gen_cls = self.mappings["OpenAIImagesGenerateNode"]
        edit_cls = self.mappings["OpenAIImagesEditNode"]
        models_cls = self.mappings["OpenAIImagesListModelsNode"]
        loras_cls = self.mappings["GufoListLorasNode"]

        self.assertTrue(math.isnan(gen_cls.IS_CHANGED(seed=-1)))
        self.assertEqual(gen_cls.IS_CHANGED(seed=42), 0)
        self.assertTrue(math.isnan(edit_cls.IS_CHANGED(seed=-1)))
        self.assertEqual(edit_cls.IS_CHANGED(seed=0), 0)
        self.assertTrue(math.isnan(models_cls.IS_CHANGED(force_refresh=True)))
        self.assertEqual(models_cls.IS_CHANGED(force_refresh=False), 0)
        self.assertTrue(math.isnan(loras_cls.IS_CHANGED(force_refresh=True)))
        self.assertEqual(loras_cls.IS_CHANGED(force_refresh=False), 0)

    def test_end_to_end_node_pipeline(self) -> None:
        fake_torch = _make_fake_torch()
        with MockImageServer(mode="gufo") as server, mock.patch.dict(
            sys.modules, {"torch": fake_torch}
        ):
            client_node = self.mappings["OpenAIImagesClientNode"]()
            (client_cfg,) = client_node.create_client(
                base_url=server.base_url,
                model="Qwen-Image-2.1",
                provider_mode="gufo",
                api_key="",
                timeout_seconds=60.0,
            )

            # Discovery nodes
            list_models = self.mappings["OpenAIImagesListModelsNode"]()
            sel_model, models_text, _, model_count = list_models.list_models(
                client=client_cfg,
                select_index=1,
                filter_substring="qwen",
                force_refresh=True,
            )
            self.assertEqual(model_count, 2)
            self.assertEqual(sel_model, "Qwen-Image-2.1-Turbo")
            self.assertIn("Qwen-Image-2.1", models_text)

            list_loras = self.mappings["GufoListLorasNode"]()
            sel_lora, loras_text, _, lora_count = list_loras.list_loras(
                client=client_cfg,
                select_index=0,
                filter_substring="",
                force_refresh=True,
            )
            self.assertEqual(lora_count, 2)
            self.assertEqual(sel_lora, "voxel")
            self.assertIn("default=0.8", loras_text)

            # LoRA stack chaining
            lora_node = self.mappings["GufoLoraStackNode"]()
            loras_1, json_1 = lora_node.stack(
                lora_name=sel_lora,
                scale=0.8,
                enabled=True,
                disable_server_defaults=False,
            )
            loras_2, json_2 = lora_node.stack(
                lora_name="fix",
                scale=0.5,
                enabled=True,
                disable_server_defaults=False,
                prev_loras=loras_1,
            )
            self.assertEqual(len(json.loads(json_1)), 1)
            self.assertEqual(len(json.loads(json_2)), 2)

            # Generate node
            gen_node = self.mappings["OpenAIImagesGenerateNode"]()
            out_img, out_mask, raw_json = gen_node.generate(
                client=client_cfg,
                prompt="Ceramic teapot",
                size_preset="1024x1024",
                width=1024,
                height=1024,
                n=1,
                seed=42,
                steps=8,
                guidance_scale=3.0,
                background="transparent",
                negative_prompt="blur",
                loras=loras_2,
                model_override=sel_model,
            )
            self.assertEqual(out_img.shape, (1, 64, 64, 3))
            self.assertEqual(out_mask.shape, (1, 64, 64))
            self.assertIn("<b64_json:", raw_json)

            # Reference list node (heterogeneous resolutions + batch unroll)
            ref_node = self.mappings["OpenAIImagesReferenceListNode"]()
            img_a = _FakeTensor(np.zeros((2, 32, 32, 3), dtype=np.float32))
            img_b = _FakeTensor(np.ones((1, 48, 64, 3), dtype=np.float32))
            refs, ref_count = ref_node.pack(image=img_a, image_2=img_b)
            self.assertEqual(ref_count, 3)

            # Edit node with mask
            edit_node = self.mappings["OpenAIImagesEditNode"]()
            base_img = _FakeTensor(np.zeros((1, 64, 64, 3), dtype=np.float32))
            mask = np.zeros((1, 64, 64), dtype=np.float32)
            mask[0, :32, :32] = 1.0
            mask_t = _FakeTensor(mask)
            edit_img, edit_mask, _ = edit_node.edit(
                client=client_cfg,
                image=base_img,
                prompt="Composite all references",
                size_preset="auto",
                width=1024,
                height=1024,
                n=1,
                seed=7,
                steps=0,
                strength=0.8,
                guidance_scale=1.0,
                background="auto",
                extra_images=refs,
                mask=mask_t,
                loras=loras_2,
            )
            self.assertEqual(edit_img.shape, (1, 64, 64, 3))
            self.assertEqual(edit_mask.shape, (1, 64, 64))
            last_req = server.requests[-1]
            self.assertEqual(len([f for f in last_req.files if f[0] == "image[]"]), 4)

    def test_example_workflows_valid_and_match_widget_counts(self) -> None:
        examples_dir = REPO_ROOT / "examples"
        workflow_files = sorted(examples_dir.glob("*.json"))
        self.assertGreaterEqual(len(workflow_files), 2)

        for wf_path in workflow_files:
            with wf_path.open("r", encoding="utf-8") as fh:
                wf = json.load(fh)
            self.assertIn("nodes", wf)
            self.assertIn("links", wf)
            for node in wf["nodes"]:
                node_type = node["type"]
                if node_type in self.mappings:
                    expected_widgets = _count_widget_inputs(self.mappings[node_type])
                    actual_widgets = len(node.get("widgets_values", []))
                    self.assertEqual(
                        actual_widgets,
                        expected_widgets,
                        msg=f"{wf_path.name}: {node_type} expected {expected_widgets} widget values, got {actual_widgets}",
                    )


if __name__ == "__main__":
    unittest.main()
