# Image backends

`seedream-5.0` is the default Tuzi ByteDance/Seedream model name in this workspace.

Available Tuzi image backends:

- `backends/seedream_5_0_tuzi.json`
- `backends/gemini_2_5_flash_image_tuzi.json`
- `backends/qwen_image_2_0_tuzi.json` (currently no available channel on this key)
- `backends/seedream_3_0_tuzi.json` (legacy alias)

For the unified Tuzi smoke script, the backend config decides the model name via its `model` field.

Available Yunwu image backends:

- `backends/yunwu_seedream_5_0.json`
- `backends/yunwu_gemini_2_5_flash_image.json`
- `backends/yunwu_qwen_image_2_0_2026_03_03.json`

These use `YUNWU_IMAGE_API_KEY` and the `https://yunwu.ai` relay via `POST /v1/images/generations`.
