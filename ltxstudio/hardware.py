from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_gb: float
    driver: str
    cuda: str


def detect_gpus() -> list[GpuInfo]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version,cuda_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=5)
    except Exception:
        return []

    gpus: list[GpuInfo] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        name, memory_mb, driver, cuda = parts[:4]
        try:
            vram_gb = round(float(memory_mb) / 1024, 1)
        except ValueError:
            vram_gb = 0.0
        gpus.append(GpuInfo(name=name, vram_gb=vram_gb, driver=driver, cuda=cuda))
    return gpus


def system_summary() -> dict:
    gpus = detect_gpus()
    best_vram = max((gpu.vram_gb for gpu in gpus), default=None)
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "gpus": [gpu.__dict__ for gpu in gpus],
        "best_vram_gb": best_vram,
    }
