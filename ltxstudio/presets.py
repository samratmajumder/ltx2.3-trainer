from __future__ import annotations

from typing import Any


MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "ltx23_dev_bf16": {
        "label": "LTX-2.3 22B Dev bf16",
        "repo": "Lightricks/LTX-2.3",
        "filename": "ltx-2.3-22b-dev.safetensors",
        "role": "trainable full-quality base",
        "min_vram_gb": 48,
    },
    "ltx23_distilled_11": {
        "label": "LTX-2.3 22B Distilled v1.1",
        "repo": "Lightricks/LTX-2.3",
        "filename": "ltx-2.3-22b-distilled-1.1.safetensors",
        "role": "fast inference, 8-step iteration",
        "min_vram_gb": 16,
    },
    "ltx23_spatial_x2": {
        "label": "LTX-2.3 Spatial Upscaler x2 v1.1",
        "repo": "Lightricks/LTX-2.3",
        "filename": "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
        "role": "two-stage high-resolution inference",
        "min_vram_gb": 16,
    },
    "ltx23_spatial_x15": {
        "label": "LTX-2.3 Spatial Upscaler x1.5",
        "repo": "Lightricks/LTX-2.3",
        "filename": "ltx-2.3-spatial-upscaler-x1.5-1.0.safetensors",
        "role": "lower-memory high-resolution inference",
        "min_vram_gb": 12,
    },
    "ltx23_temporal_x2": {
        "label": "LTX-2.3 Temporal Upscaler x2",
        "repo": "Lightricks/LTX-2.3",
        "filename": "ltx-2.3-temporal-upscaler-x2-1.0.safetensors",
        "role": "higher-FPS pipelines",
        "min_vram_gb": 16,
    },
    "ltx23_distilled_lora_384": {
        "label": "LTX-2.3 Distilled LoRA 384 v1.1",
        "repo": "Lightricks/LTX-2.3",
        "filename": "ltx-2.3-22b-distilled-lora-384-1.1.safetensors",
        "role": "two-stage distilled behavior on full model",
        "min_vram_gb": 16,
    },
}


INFERENCE_PRESETS: dict[str, dict[str, Any]] = {
    "rtx_3060_12gb": {
        "label": "RTX 3060 12 GB",
        "model_variant": "ltx23_distilled_11",
        "quantization": "fp8-cast",
        "pipeline": "DistilledPipeline",
        "width": 704,
        "height": 384,
        "seconds": 5,
        "fps": 24,
        "steps": 8,
        "notes": "Best for short previews, one-stage or distilled mode, conservative resolution.",
    },
    "rtx_a4000_16gb": {
        "label": "RTX A4000 16 GB",
        "model_variant": "ltx23_distilled_11",
        "quantization": "fp8-cast",
        "pipeline": "TI2VidOneStagePipeline",
        "width": 960,
        "height": 544,
        "seconds": 5,
        "fps": 24,
        "steps": 12,
        "notes": "Good default for local VPS inference; use x1.5 upscaler for finals if memory allows.",
    },
    "a100_80gb": {
        "label": "A100/H100 80 GB",
        "model_variant": "ltx23_dev_bf16",
        "quantization": "bf16",
        "pipeline": "TI2VidTwoStagesHQPipeline",
        "width": 1216,
        "height": 704,
        "seconds": 10,
        "fps": 24,
        "steps": 30,
        "notes": "Quality-oriented full-model pipeline and two-stage upscaling.",
    },
}


TRAINING_PRESETS: dict[str, dict[str, Any]] = {
    "l4_light_character": {
        "label": "Light character LoRA",
        "target_vram_gb": 24,
        "method": "standard_lora",
        "rank": 64,
        "alpha": 64,
        "learning_rate": 0.0001,
        "epochs": 10,
        "batch_size": 1,
        "resolution": 512,
        "caption_style": "identity plus visible attributes, avoid overfitting clothing unless intentional",
        "notes": "Useful for low-cost experiments; expect more iterations for likeness.",
    },
    "a100_character": {
        "label": "A100 character similarity",
        "target_vram_gb": 80,
        "method": "ic_lora",
        "rank": 128,
        "alpha": 128,
        "learning_rate": 0.00008,
        "epochs": 16,
        "batch_size": 2,
        "resolution": 768,
        "caption_style": "identity token, face/hair/body details, scene/action separated from identity",
        "notes": "Recommended default for character likeness with mixed images and short clips.",
    },
    "h100_high_fidelity": {
        "label": "H100 high-fidelity character",
        "target_vram_gb": 80,
        "method": "ic_lora",
        "rank": 192,
        "alpha": 192,
        "learning_rate": 0.00006,
        "epochs": 20,
        "batch_size": 2,
        "resolution": 896,
        "caption_style": "identity token with explicit persistent features and varied motion captions",
        "notes": "Use when the dataset is clean and varied; monitor previews to stop before memorization.",
    },
}


def recommend_for_vram(vram_gb: float | None) -> dict[str, Any]:
    if not vram_gb:
        inference = INFERENCE_PRESETS["rtx_a4000_16gb"]
        training = TRAINING_PRESETS["a100_character"]
    elif vram_gb <= 12:
        inference = INFERENCE_PRESETS["rtx_3060_12gb"]
        training = TRAINING_PRESETS["l4_light_character"]
    elif vram_gb <= 20:
        inference = INFERENCE_PRESETS["rtx_a4000_16gb"]
        training = TRAINING_PRESETS["l4_light_character"]
    else:
        inference = INFERENCE_PRESETS["a100_80gb"]
        training = TRAINING_PRESETS["a100_character"]
    return {"inference": inference, "training": training}
