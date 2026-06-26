from __future__ import annotations

from pathlib import Path
from typing import Any


def list_loras(loras_dir: Path) -> list[dict[str, Any]]:
    loras_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for path in sorted(loras_dir.rglob("*.safetensors"), key=lambda item: item.stat().st_mtime, reverse=True):
        rows.append(
            {
                "name": path.name,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "modified_at": path.stat().st_mtime,
            }
        )
    return rows
