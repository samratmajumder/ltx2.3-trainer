from __future__ import annotations

from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from .presets import MODEL_CATALOG


def model_status(models_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_id, spec in MODEL_CATALOG.items():
        expected = models_dir / spec["filename"]
        rows.append(
            {
                "id": model_id,
                **spec,
                "local_path": str(expected),
                "downloaded": expected.exists(),
                "size_bytes": expected.stat().st_size if expected.exists() else 0,
            }
        )
    return rows


def download_model(model_id: str, models_dir: Path) -> dict[str, Any]:
    spec = MODEL_CATALOG.get(model_id)
    if not spec:
        raise KeyError(f"Unknown model id: {model_id}")
    models_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=spec["repo"],
        filename=spec["filename"],
        local_dir=str(models_dir),
        local_dir_use_symlinks=False,
    )
    return {"id": model_id, "path": path}
