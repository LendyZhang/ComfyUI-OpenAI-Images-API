# ComfyUI-OpenAI-Images-API

ComfyUI V1 custom nodes for **OpenAI-compatible Images APIs** with first-class support for **[Gufo](https://github.com/gufo-org/gufo)** local image inference (e.g. **Qwen-Image-2.1** and its Turbo variant).

[中文文档 (README_CN.md)](README_CN.md)

## Features

- **Provider modes (`gufo` / `openai` / `openai_compatible`)**:
  - `gufo` mode enables `steps`, `seed`, `negative_prompt`, `guidance_scale`, `strength`, and `loras`, and validates Gufo constraints before sending requests (multiples of 32, max 4.5 MP output, max 10 reference images, 20 MiB / 32 MP upload limit, non-empty mask repaint region).
  - `openai` strict mode omits Gufo-only extension fields automatically so requests work cleanly against OpenAI's official API.
  - `openai_compatible` passes extension fields without Gufo-specific dimension/upload restrictions.
- **Modular ComfyUI V1 nodes (7 pure-Python nodes, zero frontend JS)**: compatible with older and newer ComfyUI versions.
- **Multi-image reference editing**: supports `IMAGE` batch unrolling and chaining up to **10 reference images of different resolutions** via `OpenAIImagesReferenceListNode`.
- **Mask inpainting & alpha transparency**: follows ComfyUI's native `LoadImage` / `MaskEditor` / `JoinImageWithAlpha` polarity conventions.
- **Gufo LoRA stack & server discovery**: chainable LoRAs with explicit `--lora-default` override (`[]`), plus `/v1/models` and `/sdapi/v1/loras` listing nodes.
- **Environment-variable secret handling**: supports literal keys, `$ENV_VAR` / `${ENV_VAR}`, `api_key_env`, and automatic fallback (`GUFO_API_KEY` → `OPENAI_API_KEY`).
- **Lightweight dependencies**: uses only `requests`, `Pillow`, and `numpy` (already shipped with ComfyUI).

---

## Installation

Clone or symlink this folder into your ComfyUI `custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/your-username/ComfyUI-OpenAI-Images-API.git
# Optional if any package is missing in your ComfyUI Python env:
pip install -r ComfyUI-OpenAI-Images-API/requirements.txt
```

Restart ComfyUI. You will find all 7 nodes under:
- `OpenAI Images API`
- `OpenAI Images API/Gufo`
- `OpenAI Images API/Discovery`

---

## Quick Start with Gufo

Start a local Gufo image server:

```bash
gufo model install qwen-image-2.1
gufo serve image --model qwen-image-2.1 --served-model-name Qwen-Image-2.1 --port 8080
```

With optional LoRA adapters:

```bash
gufo serve image --model qwen-image-2.1 --served-model-name Qwen-Image-2.1 --port 8080 \
  --lora voxel=/models/loras/Qwen-Image-2.1-Voxel-Style-3000.safetensors \
  --lora fix=/models/loras/qwen-image-2.1-fix-1.0-comfy.safetensors \
  --lora-default fix:0.8
```

Then drag one of the example workflows into ComfyUI:
- `examples/gufo_txt2img_workflow.json`
- `examples/gufo_edit_inpaint_workflow.json`

### Switching to OpenAI Official API

In **OpenAI Images API Client**:
- `base_url`: `https://api.openai.com/v1`
- `model`: `gpt-image-1` (or `dall-e-2`, etc.)
- `provider_mode`: `openai`
- `api_key`: leave empty and set `OPENAI_API_KEY` in the environment (or enter `$OPENAI_API_KEY` to avoid storing secrets in workflow JSON).

---

## Node Reference

| Node Class | Display Name | Category | Outputs |
| :--- | :--- | :--- | :--- |
| `OpenAIImagesClientNode` | `OpenAI Images API Client` | `OpenAI Images API` | `client` (`OPENAI_IMAGES_CLIENT`) |
| `OpenAIImagesGenerateNode` | `OpenAI Images Generate` | `OpenAI Images API` | `images` (`IMAGE`), `alpha_mask` (`MASK`), `raw_response_json` (`STRING`) |
| `OpenAIImagesEditNode` | `OpenAI Images Edit` | `OpenAI Images API` | `images` (`IMAGE`), `alpha_mask` (`MASK`), `raw_response_json` (`STRING`) |
| `OpenAIImagesReferenceListNode` | `OpenAI Images Reference List` | `OpenAI Images API` | `refs` (`OPENAI_IMAGES_REFS`), `count` (`INT`) |
| `GufoLoraStackNode` | `Gufo LoRA Stack` | `OpenAI Images API/Gufo` | `loras` (`GUFO_LORAS`), `loras_json` (`STRING`) |
| `OpenAIImagesListModelsNode` | `OpenAI Images List Models` | `OpenAI Images API/Discovery` | `selected_model`, `models_text`, `raw_json`, `count` |
| `GufoListLorasNode` | `Gufo List LoRAs` | `OpenAI Images API/Gufo` | `selected_lora`, `loras_text`, `raw_json`, `count` |

### Key Parameter Conventions

- **`size_preset` + `width` / `height`**: All built-in presets (`auto`, `1024x1024`, `1024x1536`, `1536x1024`, `1344x768`, `768x1344`, `1152x896`, `896x1152`, `1280x736`, `512x512`, `2048x2048`) satisfy Gufo's rules. `width` and `height` only apply when `size_preset = "custom"`.
- **`steps = 0`**: Omits `steps` so the server uses `--steps-default` (works seamlessly for both standard 40-step models and 8-step Turbo checkpoints).
- **`seed = -1`**: Omits `seed` (server-side randomness) and returns `NaN` from `IS_CHANGED` to bypass ComfyUI caching.
- **`loras` three-state behavior**:
  1. Disconnected (or `enabled=False` with `disable_server_defaults=False`) → omits `loras` field so Gufo applies `--lora-default`.
  2. Empty stack with `disable_server_defaults=True` → sends `"loras": []` to explicitly disable server defaults.
  3. One or more enabled LoRAs → sends `[{"name": "...", "scale": ...}]` in stack order (as JSON text in multipart edits).
- **Multipart image field naming**: uses repeated `image[]` in `gufo` mode or when uploading multiple images; uses `image` for single-image requests in `openai` / `openai_compatible` modes.

### `MASK` & Alpha Polarity

Follows ComfyUI's built-in `LoadImage` convention:

- **Output (`alpha_mask`)**: `mask = 1.0 - alpha / 255.0` (transparent = `1.0`, opaque = `0.0`; all zeros when no alpha channel is returned). Connect `images` + `alpha_mask` to `JoinImageWithAlpha` → `SaveImage` to save transparent PNGs.
- **Input (`mask` on Edit node)**: with `invert_mask=False`, painted white mask (`1.0`) maps to PNG `alpha=0` (transparent → repainted by Gufo/OpenAI), and `0.0` maps to `alpha=255` (opaque → preserved).

---

## Troubleshooting

- **Gufo size rejected**: In `gufo` mode, non-`auto` dimensions must be multiples of `32`, within `64..4096`, and `width * height <= 4,500,000` (4.5 MP).
- **Edit payload too large**: Gufo enforces `<= 10` images, `<= 20 MiB` total uploaded bytes, and `<= 32 MP` total input pixels. Switch `upload_format` to `jpeg` or downscale reference images.
- **Mask rejected (no repaint region)**: Ensure at least one pixel resolves to `alpha < 128` after polarity conversion (paint a mask region or toggle `invert_mask`).
- **Timeouts on large images / many steps**: Increase `timeout_seconds` on `OpenAIImagesClientNode` (default `300.0`).

---

## Testing

Run the automated unit and loopback mock HTTP tests (no GPU, PyTorch, or running server required):

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q __init__.py core nodes scripts tests
```

Or smoke-test against a live Gufo server:

```bash
python3 scripts/live_test_gufo.py --base-url http://127.0.0.1:8080/v1 --model Qwen-Image-2.1
```

## License

MIT License. See [LICENSE](LICENSE).
