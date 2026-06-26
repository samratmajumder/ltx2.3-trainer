from __future__ import annotations

import shutil
import re
from pathlib import Path
from typing import Iterable

from fastapi import UploadFile

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}


def safe_dataset_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "dataset"


def media_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if suffix == ".txt":
        return "caption"
    return "other"


def caption_for_media(media_path: Path, all_files: Iterable[Path]) -> str:
    candidates = {
        media_path.with_suffix(".txt").name.lower(),
        f"{media_path.stem}.caption.txt".lower(),
    }
    for file_path in all_files:
        if file_path.name.lower() in candidates and file_path.exists():
            return file_path.read_text(encoding="utf-8", errors="ignore").strip()
    return ""


async def save_upload(upload: UploadFile, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(upload.filename or "upload.bin").name
    target = target_dir / safe_name
    counter = 1
    while target.exists():
        target = target_dir / f"{Path(safe_name).stem}_{counter}{Path(safe_name).suffix}"
        counter += 1
    with target.open("wb") as handle:
        shutil.copyfileobj(upload.file, handle)
    return target


def simple_caption_hint(filename: str, identity_token: str) -> str:
    stem = Path(filename).stem.replace("_", " ").replace("-", " ")
    return f"{identity_token} in {stem}".strip()
