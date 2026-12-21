from __future__ import annotations

import unittest

from core.auth import parse_custom_headers, resolve_api_key
from core.types import ClientConfig, LoraConfig, LoraSpec
from core.validation import (
    SIZE_PRESETS,
    parse_extra_body_json,
    resolve_size,
    validate_edit_images_limits,
    validate_loras,
    validate_n,
    validate_steps,
    validate_strength,
)


class TestAuthAndUrls(unittest.TestCase):
    def test_literal_api_key(self) -> None:
        self.assertEqual(resolve_api_key("sk-123", "", "openai", environ={}), "sk-123")

    def test_env_var_reference_formats(self) -> None:
        env = {"MY_KEY": "secret-abc"}
        self.assertEqual(resolve_api_key("$MY_KEY", "", "openai", environ=env), "secret-abc")
        self.assertEqual(resolve_api_key("${MY_KEY}", "", "gufo", environ=env), "secret-abc")

    def test_missing_env_var_reference_raises(self) -> None:
        with self.assertRaises(ValueError):
            resolve_api_key("$MISSING_KEY", "", "gufo", environ={})

    def test_explicit_api_key_env(self) -> None:
        env = {"CUSTOM_TOKEN": "tok-999"}
        self.assertEqual(resolve_api_key("", "CUSTOM_TOKEN", "gufo", environ=env), "tok-999")
        with self.assertRaises(ValueError):
            resolve_api_key("", "MISSING_ENV", "gufo", environ=env)

    def test_fallback_priority_for_gufo_vs_openai(self) -> None:
        env = {"GUFO_API_KEY": "gufo-k", "OPENAI_API_KEY": "oai-k"}
        self.assertEqual(resolve_api_key("", "", "gufo", environ=env), "gufo-k")
        self.assertEqual(
            resolve_api_key("", "", "gufo", environ={"OPENAI_API_KEY": "oai-k"}),
            "oai-k",
        )
        self.assertEqual(resolve_api_key("", "", "openai", environ=env), "oai-k")

    def test_missing_key_allowed_for_gufo_rejected_for_openai(self) -> None:
        self.assertIsNone(resolve_api_key("", "", "gufo", environ={}))
        self.assertIsNone(resolve_api_key("", "", "openai_compatible", environ={}))
        with self.assertRaises(ValueError):
            resolve_api_key("", "", "openai", environ={})

    def test_parse_custom_headers(self) -> None:
        self.assertEqual(parse_custom_headers(""), ())
        self.assertEqual(
            parse_custom_headers('{"X-Test": "1", "X-Env": "dev"}'),
            (("X-Test", "1"), ("X-Env", "dev")),
        )
        with self.assertRaises(ValueError):
            parse_custom_headers("[1, 2, 3]")
        with self.assertRaises(ValueError):
            parse_custom_headers('{"X-Num": 42}')

    def test_url_normalization(self) -> None:
        c1 = ClientConfig(base_url="http://127.0.0.1:8080", model="m")
        self.assertEqual(c1.normalized_base_url(), "http://127.0.0.1:8080/v1")
        self.assertEqual(c1.server_root_url(), "http://127.0.0.1:8080")

        c2 = ClientConfig(base_url="http://127.0.0.1:8080/v1/", model="m")
        self.assertEqual(c2.normalized_base_url(), "http://127.0.0.1:8080/v1")
        self.assertEqual(c2.server_root_url(), "http://127.0.0.1:8080")

        c3 = ClientConfig(base_url="https://example.com/proxy/api/v1", model="m")
        self.assertEqual(c3.normalized_base_url(), "https://example.com/proxy/api/v1")
        self.assertEqual(c3.server_root_url(), "https://example.com/proxy/api")

        with self.assertRaises(ValueError):
            ClientConfig(base_url="ftp://bad-scheme", model="m").normalized_base_url()


class TestValidation(unittest.TestCase):
    def test_all_size_presets_valid_for_gufo(self) -> None:
        for preset in SIZE_PRESETS:
            if preset == "custom":
                continue
            resolved = resolve_size(preset, 1024, 1024, "gufo")
            self.assertEqual(resolved, preset)

    def test_custom_size_gufo_constraints(self) -> None:
        self.assertEqual(resolve_size("custom", 1024, 768, "gufo"), "1024x768")
        # Not multiple of 32
        with self.assertRaises(ValueError):
            resolve_size("custom", 1000, 1000, "gufo")
        # Side > 4096
        with self.assertRaises(ValueError):
            resolve_size("custom", 4128, 512, "gufo")
        # Total pixels > 4.5 MP (2048 * 2208 = 4,521,984)
        with self.assertRaises(ValueError):
            resolve_size("custom", 2048, 2208, "gufo")
        # Non-32 allowed for openai_compatible
        self.assertEqual(resolve_size("custom", 1000, 700, "openai_compatible"), "1000x700")

    def test_steps_and_numeric_bounds(self) -> None:
        validate_steps(0, "gufo")
        validate_steps(8, "gufo")
        validate_steps(100, "gufo")
        with self.assertRaises(ValueError):
            validate_steps(1, "gufo")
        with self.assertRaises(ValueError):
            validate_steps(101, "gufo")
        with self.assertRaises(ValueError):
            validate_steps(-1, "openai")

        validate_n(1)
        validate_n(10)
        with self.assertRaises(ValueError):
            validate_n(11)

        validate_strength(0.01)
        validate_strength(1.0)
        with self.assertRaises(ValueError):
            validate_strength(0.0)

    def test_loras_validation_and_three_state_payload(self) -> None:
        self.assertIsNone(LoraConfig().to_api_payload())
        self.assertEqual(LoraConfig(disable_defaults=True).to_api_payload(), [])
        cfg = LoraConfig(items=(LoraSpec("voxel_v1", 0.8), LoraSpec("fix-2", 1.0)))
        validate_loras(cfg)
        self.assertEqual(
            cfg.to_api_payload(),
            [{"name": "voxel_v1", "scale": 0.8}, {"name": "fix-2", "scale": 1.0}],
        )

        # Invalid name
        with self.assertRaises(ValueError):
            validate_loras(LoraConfig(items=(LoraSpec("bad name!", 1.0),)))
        # Invalid scale
        with self.assertRaises(ValueError):
            validate_loras(LoraConfig(items=(LoraSpec("ok", 10.5),)))
        # Too many LoRAs
        too_many = LoraConfig(items=tuple(LoraSpec(f"l{i}", 1.0) for i in range(17)))
        with self.assertRaises(ValueError):
            validate_loras(too_many)

    def test_parse_extra_body_json(self) -> None:
        self.assertEqual(parse_extra_body_json(""), {})
        self.assertEqual(parse_extra_body_json('{"foo": 1, "bar": [2]}'), {"foo": 1, "bar": [2]})
        with self.assertRaises(ValueError):
            parse_extra_body_json("[1, 2]")
        with self.assertRaises(ValueError):
            parse_extra_body_json("{bad json")

    def test_validate_edit_images_limits(self) -> None:
        ok = [(b"x" * 100, 512, 512) for _ in range(10)]
        validate_edit_images_limits(ok, "gufo")
        with self.assertRaises(ValueError):
            validate_edit_images_limits([], "gufo")
        with self.assertRaises(ValueError):
            validate_edit_images_limits([(b"x", 64, 64)] * 11, "gufo")
        with self.assertRaises(ValueError):
            validate_edit_images_limits([(b"x" * (21 * 1024 * 1024), 64, 64)], "gufo")
        with self.assertRaises(ValueError):
            validate_edit_images_limits([(b"x", 6000, 6000)], "gufo")


if __name__ == "__main__":
    unittest.main()
