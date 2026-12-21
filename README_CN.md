# ComfyUI-OpenAI-Images-API

面向 **OpenAI 兼容 Images API** 的 ComfyUI V1 自定义节点包，并对 **[Gufo](https://github.com/gufo-org/gufo)** 本地图像推理引擎（如 **Qwen-Image-2.1** 及其 Turbo 变体）提供一等支持。

[English Documentation (README.md)](README.md)

## 核心特性

- **多兼容模式（`gufo` / `openai` / `openai_compatible`）**：
  - `gufo` 模式完整支持 `steps`、`seed`、`negative_prompt`、`guidance_scale`、`strength`、`loras`，并在请求发送前校验 Gufo 约束（32 倍数尺寸、4.5 MP 上限、最多 10 张参考图、20 MiB / 32 MP 输入限制、非空重绘 Mask）。
  - `openai` 严格模式自动省略 Gufo 扩展字段，避免官方接口报 400 错误。
  - `openai_compatible` 发送扩展字段，但不施加 Gufo 专属尺寸/体积限制。
- **纯 Python 7 节点 V1 架构**：零前端 JS 维护成本，兼容各版本 ComfyUI。
- **多参考图编辑（最多 10 张、支持不同分辨率）**：既支持单端口 batch 自动拆帧，也支持通过 `OpenAIImagesReferenceListNode` 链式打包不同分辨率参考图。
- **Mask 局部重绘与透明背景输出**：严格对齐 ComfyUI 原生 `LoadImage` / `MaskEditor` / `JoinImageWithAlpha` 极性约定。
- **Gufo LoRA 栈与服务端列表查询**：支持链式叠加 LoRA、显式禁用 `--lora-default`（发送 `[]`），以及调用 `/v1/models` 和 `/sdapi/v1/loras` 动态发现模型/LoRA。
- **环境变量密钥回退**：支持字面量、`$ENV_VAR` / `${ENV_VAR}`、`api_key_env`，留空时按 `GUFO_API_KEY` → `OPENAI_API_KEY` 自动回退，避免在 workflow JSON 中泄露明文密钥。
- **零重型新增依赖**：仅依赖 ComfyUI 默认自带的 `requests`、`Pillow`、`numpy`。

---

## 安装

将仓库克隆或软链至 `ComfyUI/custom_nodes/`：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/your-username/ComfyUI-OpenAI-Images-API.git
# 若 ComfyUI Python 环境缺少依赖可手动安装：
pip install -r ComfyUI-OpenAI-Images-API/requirements.txt
```

重启 ComfyUI 后，在节点分类中可找到全部 7 个节点：
- `OpenAI Images API`
- `OpenAI Images API/Gufo`
- `OpenAI Images API/Discovery`

---

## Gufo 快速上手

启动本地 Gufo 图像服务：

```bash
gufo model install qwen-image-2.1
gufo serve image --model qwen-image-2.1 --served-model-name Qwen-Image-2.1 --port 8080
```

如需加载 LoRA：

```bash
gufo serve image --model qwen-image-2.1 --served-model-name Qwen-Image-2.1 --port 8080 \
  --lora voxel=/models/loras/Qwen-Image-2.1-Voxel-Style-3000.safetensors \
  --lora fix=/models/loras/qwen-image-2.1-fix-1.0-comfy.safetensors \
  --lora-default fix:0.8
```

可将以下示例工作流直接拖入 ComfyUI：
- `examples/gufo_txt2img_workflow.json`（文生图 + LoRA 节点）
- `examples/gufo_edit_inpaint_workflow.json`（多参考图 + Mask 局部重绘 + 透明通道合并）

### 切换至 OpenAI 官方接口

在 **OpenAI Images API Client** 节点中：
- `base_url`：`https://api.openai.com/v1`
- `model`：`gpt-image-1`（或 `dall-e-2` 等）
- `provider_mode`：`openai`
- `api_key`：留空并通过环境变量 `OPENAI_API_KEY` 提供（或填写 `$OPENAI_API_KEY`）。

---

## 节点清单

| 节点类名 | 显示名称 | 分类 | 输出 |
| :--- | :--- | :--- | :--- |
| `OpenAIImagesClientNode` | `OpenAI Images API Client` | `OpenAI Images API` | `client` (`OPENAI_IMAGES_CLIENT`) |
| `OpenAIImagesGenerateNode` | `OpenAI Images Generate` | `OpenAI Images API` | `images` (`IMAGE`), `alpha_mask` (`MASK`), `raw_response_json` (`STRING`) |
| `OpenAIImagesEditNode` | `OpenAI Images Edit` | `OpenAI Images API` | `images` (`IMAGE`), `alpha_mask` (`MASK`), `raw_response_json` (`STRING`) |
| `OpenAIImagesReferenceListNode` | `OpenAI Images Reference List` | `OpenAI Images API` | `refs` (`OPENAI_IMAGES_REFS`), `count` (`INT`) |
| `GufoLoraStackNode` | `Gufo LoRA Stack` | `OpenAI Images API/Gufo` | `loras` (`GUFO_LORAS`), `loras_json` (`STRING`) |
| `OpenAIImagesListModelsNode` | `OpenAI Images List Models` | `OpenAI Images API/Discovery` | `selected_model`, `models_text`, `raw_json`, `count` |
| `GufoListLorasNode` | `Gufo List LoRAs` | `OpenAI Images API/Gufo` | `selected_lora`, `loras_text`, `raw_json`, `count` |

### 关键参数说明

- **`size_preset` + `width` / `height`**：内置预设均符合 Gufo 规范（32 倍数、`<= 4096`、`<= 4.5 MP`）；`width` / `height` 仅在 `size_preset = "custom"` 时生效。
- **`steps = 0`**：不发送 `steps` 字段，交由服务端 `--steps-default` 决定（同时兼容 40 步标准模型与 8 步 Turbo 模型）。
- **`seed = -1`**：不发送 `seed`（服务端随机），同时 `IS_CHANGED` 返回 `NaN` 跳过 ComfyUI 缓存。
- **`loras` 三态语义**：
  1. 未连接或无启用项且未勾选 `disable_server_defaults` → 省略 `loras` 字段（沿用服务端 `--lora-default`）。
  2. 无启用项且勾选 `disable_server_defaults` → 发送 `"loras": []`（显式禁用服务端默认 LoRA）。
  3. 有启用项 → 按链式顺序发送 `[{"name": "...", "scale": ...}]`（编辑接口自动序列化为 multipart 表单文本）。
- **Multipart 图片字段名**：`gufo` 模式或多图（`> 1`）发送重复 `image[]` 字段；`openai` / `openai_compatible` 单图发送 `image` 字段。

### `MASK` 与 Alpha 极性约定

与 ComfyUI 内置 `LoadImage` 保持完全一致：

- **输出 `alpha_mask`**：`mask = 1.0 - alpha / 255.0`（透明像素 = `1.0`，不透明像素 = `0.0`；无透明通道时返回全 `0.0`）。可将 `images` 与 `alpha_mask` 接至 `JoinImageWithAlpha` → `SaveImage` 保存透明 PNG。
- **输入 `mask`（Edit 节点）**：默认 `invert_mask=False` 时，ComfyUI 涂抹重绘区 `mask = 1.0` 自动转为 PNG `alpha = 0`（透明 → 重绘），`0.0` 转为 `alpha = 255`（不透明 → 保留）。

---

## 常见问题排查

- **Gufo 尺寸报错**：`gufo` 模式下非 `auto` 尺寸必须为 32 的倍数、单边 `64..4096`、总像素 `<= 4,500,000`（4.5 MP）。
- **参考图体积或像素超限**：Gufo 限制最多 10 张、总字节 `<= 20 MiB`、总像素 `<= 32 MP`。可切换 `upload_format` 为 `jpeg` 或先缩放参考图。
- **Mask 被拒绝**：确保转换后的 PNG 至少包含一个 `alpha < 128` 的重绘像素（或尝试切换 `invert_mask`）。
- **大图/高步数超时**：在 `OpenAIImagesClientNode` 中调大 `timeout_seconds`（默认 `300.0`）。

---

## 测试

运行自动化单元测试与回环 Mock HTTP 集成测试（无需 GPU、PyTorch 或运行中的 Gufo 服务）：

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q __init__.py core nodes scripts tests
```

连接真实 Gufo 服务做端到端冒烟测试：

```bash
python3 scripts/live_test_gufo.py --base-url http://127.0.0.1:8080/v1 --model Qwen-Image-2.1
```

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
