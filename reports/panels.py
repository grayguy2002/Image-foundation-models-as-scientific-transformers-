from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def render_image_panel(items: list[dict[str, Any]], output_path: str | Path) -> Path:
    tile = 192
    label_h = 48
    columns = ["target", "condition", "candidate", "err_condition", "err_candidate", "drift"]
    target_path = Path(output_path).expanduser().resolve()
    if not items:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (tile * len(columns), label_h + tile), "white").save(target_path)
        return target_path

    panel = Image.new("RGB", (tile * len(columns), (tile + label_h) * len(items)), "white")
    draw = ImageDraw.Draw(panel)

    for row_i, item in enumerate(items):
        y0 = row_i * (tile + label_h)
        target = item["target"]
        condition = item["condition"]
        candidate = item["candidate"]
        cross_modal_condition = bool(item.get("cross_modal_condition", False))
        error_scale = 0.12 if cross_modal_condition else max(float(np.percentile(np.abs(condition - target), 99)), 0.12)
        drift_scale = 0.05 if cross_modal_condition else max(float(np.percentile(np.abs(candidate - condition), 99)), 0.05)

        def display(arr: np.ndarray) -> Image.Image:
            data = np.clip(arr * 255, 0, 255).astype(np.uint8)
            if data.ndim == 3 and data.shape[-1] == 3:
                return Image.fromarray(data, mode="RGB").resize((tile, tile), Image.Resampling.NEAREST)
            return Image.fromarray(data).resize((tile, tile), Image.Resampling.NEAREST).convert("RGB")

        def error(arr: np.ndarray, ref: np.ndarray, scale: float) -> Image.Image:
            err = np.clip(np.abs(arr - ref) / scale, 0, 1)
            if err.ndim == 3:
                err = np.sqrt(np.mean(np.square(err), axis=-1))
            rgb = np.zeros((err.shape[0], err.shape[1], 3), dtype=np.uint8)
            rgb[..., 0] = (err * 255).astype(np.uint8)
            rgb[..., 1] = np.clip((err - 0.25) * 255 * 1.5, 0, 255).astype(np.uint8)
            return Image.fromarray(rgb).resize((tile, tile), Image.Resampling.NEAREST)

        def na_tile(text: str) -> Image.Image:
            image = Image.new("RGB", (tile, tile), (245, 245, 245))
            tile_draw = ImageDraw.Draw(image)
            tile_draw.text((12, 78), text, fill=(70, 70, 70))
            return image

        images = {
            "target": display(target),
            "condition": display(condition),
            "candidate": display(candidate),
            "err_condition": na_tile("cross-modal\nN/A") if cross_modal_condition else error(condition, target, error_scale),
            "err_candidate": error(candidate, target, error_scale),
            "drift": na_tile("cross-modal\nN/A") if cross_modal_condition else error(candidate, condition, drift_scale),
        }
        labels = {
            "target": f"{item['index']:03d} target",
            "condition": f"condition R{item['condition_rmse']:.2f} S{item['condition_ssim']:.3f}",
            "candidate": f"candidate R{item['candidate_rmse']:.2f} S{item['candidate_ssim']:.3f}",
            "err_condition": "err condition",
            "err_candidate": "err candidate",
            "drift": f"drift R{item['drift_rmse']:.2f}",
        }
        for col_i, name in enumerate(columns):
            x0 = col_i * tile
            panel.paste(images[name], (x0, y0 + label_h))
            draw.text((x0 + 4, y0 + 5), labels[name], fill=(0, 0, 0))
            if name == "candidate":
                draw.text((x0 + 4, y0 + 24), f"mean shift {item['mean_shift']:.2f}", fill=(0, 0, 0))

    target_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(target_path)
    return target_path
