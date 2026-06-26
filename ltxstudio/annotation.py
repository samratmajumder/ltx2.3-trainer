from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import AppConfig
from .datasets import simple_caption_hint


@dataclass(frozen=True)
class AnnotationResult:
    caption: str
    source: str
    error: str = ""


def annotate_asset(config: AppConfig, asset: dict, identity_token: str) -> AnnotationResult:
    annotation = config.section("annotation")
    mode = str(annotation.get("mode", "template"))
    if mode != "command":
        return AnnotationResult(simple_caption_hint(asset["filename"], identity_token), "template")

    template = str(annotation.get("command_template", "")).strip()
    if not template:
        return AnnotationResult(simple_caption_hint(asset["filename"], identity_token), "template", "No command_template configured")

    path = Path(asset["path"])
    command = template.format(
        path=str(path),
        filename=path.name,
        identity_token=identity_token,
    )
    try:
        result = subprocess.run(
            shlex.split(command),
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except Exception as exc:
        return AnnotationResult(simple_caption_hint(asset["filename"], identity_token), "template", str(exc))

    caption = (result.stdout or "").strip().splitlines()[0:1]
    if result.returncode == 0 and caption:
        text = caption[0].strip()
        if identity_token and identity_token not in text:
            text = f"{identity_token}, {text}"
        return AnnotationResult(text, "command")

    error = (result.stderr or result.stdout or f"Caption command exited {result.returncode}").strip()
    return AnnotationResult(simple_caption_hint(asset["filename"], identity_token), "template", error)
