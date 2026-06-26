from __future__ import annotations

import shutil
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .annotation import annotate_asset
from .auth import AuthManager, require_auth
from .config import ROOT, AppConfig, load_config
from .datasets import caption_for_media, media_type_for, safe_dataset_name, save_upload
from .db import Database
from .hardware import system_summary
from .jobs import JobQueue
from .loras import list_loras
from .ltx_runner import LtxRunner, frame_count, normalize_dimension
from .models import download_model, model_status
from .presets import INFERENCE_PRESETS, MODEL_CATALOG, TRAINING_PRESETS, recommend_for_vram


WEB_DIR = ROOT / "web"


class LoginRequest(BaseModel):
    password: str


class ModelDownloadRequest(BaseModel):
    model_id: str


class CaptionRequest(BaseModel):
    caption: str


class AutoCaptionRequest(BaseModel):
    identity_token: str = "CHARACTER_TOKEN"
    overwrite: bool = False


class InferenceRequest(BaseModel):
    mode: str = Field(pattern="^(text_to_video|image_to_video)$")
    prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    preset: str = "rtx_a4000_16gb"
    model_variant: str = "ltx23_distilled_11"
    quantization: str = "fp8-cast"
    pipeline: str | None = None
    width: int = 960
    height: int = 544
    seconds: float = 5
    fps: int = 24
    steps: int = 12
    seed: int = -1
    image_path: str | None = None
    lora_path: str | None = None
    lora_scale: float = 1.0


class TrainingRequest(BaseModel):
    dataset_id: int
    identity_token: str = "CHARACTER_TOKEN"
    preset: str = "a100_character"
    method: str | None = None
    rank: int | None = None
    alpha: int | None = None
    dropout: float = 0.0
    learning_rate: float | None = None
    epochs: int | None = None
    batch_size: int | None = None
    resolution: int | None = None
    resume_checkpoint: str | None = None


def create_app(config: AppConfig | None = None) -> FastAPI:
    config = config or load_config()
    db = Database(config.database_path)
    runner = LtxRunner(config, db)
    jobs = JobQueue(db, runner)

    app = FastAPI(title="LTX Studio", version="0.1.0")
    app.state.config = config
    app.state.db = db
    app.state.jobs = jobs
    app.state.auth = AuthManager(config.password, config.session_secret)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    def authed(request: Request) -> bool:
        require_auth(request)
        return True

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.post("/api/login")
    def login(payload: LoginRequest, response: Response, request: Request) -> dict[str, Any]:
        manager: AuthManager = request.app.state.auth
        if not manager.verify_password(payload.password):
            raise HTTPException(status_code=401, detail="Invalid password")
        manager.set_cookie(response)
        return {"ok": True}

    @app.post("/api/logout")
    def logout(response: Response, request: Request) -> dict[str, Any]:
        request.app.state.auth.clear_cookie(response)
        return {"ok": True}

    @app.get("/api/bootstrap")
    def bootstrap(request: Request) -> dict[str, Any]:
        manager: AuthManager = request.app.state.auth
        authenticated = manager.verify_session(request.cookies.get("ltxstudio_session"))
        return {
            "authenticated": authenticated,
            "dry_run": config.dry_run,
            "defaults": config.section("defaults"),
        }

    @app.get("/api/system")
    def api_system(auth: bool = Depends(authed)) -> dict[str, Any]:
        summary = system_summary()
        summary["recommendation"] = recommend_for_vram(summary["best_vram_gb"])
        return summary

    @app.get("/api/presets")
    def api_presets(auth: bool = Depends(authed)) -> dict[str, Any]:
        return {
            "models": MODEL_CATALOG,
            "inference": INFERENCE_PRESETS,
            "training": TRAINING_PRESETS,
        }

    @app.get("/api/models")
    def api_models(auth: bool = Depends(authed)) -> list[dict[str, Any]]:
        return model_status(config.path("models_dir"))

    @app.get("/api/loras")
    def api_loras(auth: bool = Depends(authed)) -> list[dict[str, Any]]:
        return list_loras(config.path("loras_dir"))

    @app.post("/api/models/download")
    def api_download_model(payload: ModelDownloadRequest, auth: bool = Depends(authed)) -> dict[str, Any]:
        try:
            return download_model(payload.model_id, config.path("models_dir"))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/datasets")
    async def create_dataset(
        name: Annotated[str, Form()],
        files: Annotated[list[UploadFile], File()],
        auth: bool = Depends(authed),
    ) -> dict[str, Any]:
        dataset_name = safe_dataset_name(name)
        dataset_dir = config.path("uploads_dir") / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        dataset_id = db.create_dataset(dataset_name, dataset_dir)
        saved_paths: list[Path] = []
        for upload in files:
            saved_paths.append(await save_upload(upload, dataset_dir))
        for path in saved_paths:
            media_type = media_type_for(path)
            if media_type not in {"image", "video"}:
                continue
            caption = caption_for_media(path, saved_paths)
            db.add_asset(dataset_id, path.name, path, media_type, caption)
        return {"id": dataset_id, "asset_count": len(db.list_assets(dataset_id))}

    @app.get("/api/datasets")
    def list_datasets(auth: bool = Depends(authed)) -> list[dict[str, Any]]:
        return db.list_datasets()

    @app.get("/api/datasets/{dataset_id}/assets")
    def list_assets(dataset_id: int, auth: bool = Depends(authed)) -> list[dict[str, Any]]:
        return db.list_assets(dataset_id)

    @app.put("/api/assets/{asset_id}/caption")
    def update_caption(asset_id: int, payload: CaptionRequest, auth: bool = Depends(authed)) -> dict[str, Any]:
        db.update_caption(asset_id, payload.caption)
        return {"ok": True}

    @app.post("/api/datasets/{dataset_id}/auto-caption")
    def auto_caption(dataset_id: int, payload: AutoCaptionRequest, auth: bool = Depends(authed)) -> dict[str, Any]:
        count = 0
        errors: list[str] = []
        for asset in db.list_assets(dataset_id):
            if payload.overwrite or not asset["caption"]:
                result = annotate_asset(config, asset, payload.identity_token)
                db.update_caption(asset["id"], result.caption)
                count += 1
                if result.error:
                    errors.append(f"{asset['filename']}: {result.error}")
        return {"updated": count, "errors": errors}

    @app.post("/api/uploads/reference-image")
    async def upload_reference_image(
        file: Annotated[UploadFile, File()],
        auth: bool = Depends(authed),
    ) -> dict[str, Any]:
        target = await save_upload(file, config.path("uploads_dir") / "_references")
        return {"path": str(target)}

    @app.post("/api/inference")
    def start_inference(payload: InferenceRequest, auth: bool = Depends(authed)) -> dict[str, Any]:
        request = payload.model_dump()
        request["width"] = normalize_dimension(request["width"])
        request["height"] = normalize_dimension(request["height"])
        request["frames"] = frame_count(request["seconds"], request["fps"])
        title = f"{payload.mode}: {payload.prompt[:60]}"
        job_id = jobs.enqueue("inference", title, request)
        return {"job_id": job_id}

    @app.post("/api/training")
    def start_training(payload: TrainingRequest, auth: bool = Depends(authed)) -> dict[str, Any]:
        if not db.list_assets(payload.dataset_id):
            raise HTTPException(status_code=400, detail="Dataset has no trainable image or video assets")
        request = payload.model_dump()
        title = f"LoRA training dataset {payload.dataset_id}"
        job_id = jobs.enqueue("training", title, request)
        return {"job_id": job_id}

    @app.get("/api/jobs")
    def list_jobs(auth: bool = Depends(authed)) -> list[dict[str, Any]]:
        return db.list_jobs()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int, auth: bool = Depends(authed)) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/history")
    def history(auth: bool = Depends(authed)) -> list[dict[str, Any]]:
        return db.list_history()

    @app.delete("/api/history")
    def clear_history(auth: bool = Depends(authed)) -> dict[str, Any]:
        db.clear_history()
        return {"ok": True}

    @app.get("/outputs/{path:path}")
    def output_file(path: str, auth: bool = Depends(authed)) -> FileResponse:
        target = (config.path("outputs_dir") / path).resolve()
        outputs_dir = config.path("outputs_dir").resolve()
        if outputs_dir not in target.parents and target != outputs_dir:
            raise HTTPException(status_code=404, detail="Not found")
        if not target.exists() or target.is_dir():
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(target)

    @app.post("/api/config/copy-example")
    def copy_example(auth: bool = Depends(authed)) -> dict[str, Any]:
        if config.config_path.exists():
            return {"ok": True, "path": str(config.config_path), "created": False}
        shutil.copyfile(ROOT / "config.example.yaml", config.config_path)
        return {"ok": True, "path": str(config.config_path), "created": True}

    return app


app = create_app()
