from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

import yaml

from .config import AppConfig
from .db import Database
from .presets import INFERENCE_PRESETS, MODEL_CATALOG, TRAINING_PRESETS

PIPELINE_MODULES = {
    "TI2VidTwoStagesPipeline": "ltx_pipelines.ti2vid_two_stages",
    "TI2VidTwoStagesHQPipeline": "ltx_pipelines.ti2vid_two_stages_hq",
    "TI2VidOneStagePipeline": "ltx_pipelines.ti2vid_one_stage",
    "DistilledPipeline": "ltx_pipelines.distilled",
    "ICLoraPipeline": "ltx_pipelines.ic_lora",
}


def frame_count(seconds: float, fps: int) -> int:
    frames = max(9, int(seconds * fps))
    remainder = (frames - 1) % 8
    if remainder:
        frames += 8 - remainder
    return frames


def normalize_dimension(value: int) -> int:
    return max(32, int(round(value / 32) * 32))


def _quote(parts: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def _quote_many(commands: list[list[str]]) -> str:
    return "\n".join(_quote(command) for command in commands)


def build_inference_command(config: AppConfig, request: dict[str, Any], output_path: Path) -> list[str]:
    runtime = config.section("runtime")
    uv = str(runtime.get("uv_bin", "uv"))
    preset_id = request.get("preset") or config.section("defaults").get("inference_preset")
    preset = INFERENCE_PRESETS.get(str(preset_id), INFERENCE_PRESETS["rtx_a4000_16gb"])
    model_id = request.get("model_variant") or preset["model_variant"]
    model = MODEL_CATALOG.get(str(model_id), MODEL_CATALOG["ltx23_distilled_11"])
    models_dir = config.path("models_dir")
    model_path = models_dir / model["filename"]
    pipeline_name = str(request.get("pipeline") or preset["pipeline"])
    pipeline_module = PIPELINE_MODULES.get(pipeline_name, "ltx_pipelines.ti2vid_one_stage")
    width = normalize_dimension(int(request.get("width") or preset["width"]))
    height = normalize_dimension(int(request.get("height") or preset["height"]))
    fps = int(request.get("fps") or preset["fps"])
    seconds = float(request.get("seconds") or preset["seconds"])
    frames = frame_count(seconds, fps)
    mode = request.get("mode", "text_to_video")

    args = [
        uv,
        "run",
        "python",
        "-m",
        pipeline_module,
        "--checkpoint-path",
        str(model_path),
        "--prompt",
        str(request["prompt"]),
        "--width",
        str(width),
        "--height",
        str(height),
        "--num-frames",
        str(frames),
        "--frame-rate",
        str(fps),
        "--num-inference-steps",
        str(request.get("steps") or preset["steps"]),
        "--seed",
        str(request.get("seed") or -1),
        "--quantization",
        str(request.get("quantization") or preset["quantization"]),
        "--output-path",
        str(output_path),
    ]
    if request.get("negative_prompt"):
        args.extend(["--negative-prompt", str(request["negative_prompt"])])
    if pipeline_name in {"TI2VidTwoStagesPipeline", "TI2VidTwoStagesHQPipeline", "DistilledPipeline"}:
        upsampler = models_dir / MODEL_CATALOG["ltx23_spatial_x2"]["filename"]
        args.extend(["--spatial-upsampler-path", str(upsampler)])
    if pipeline_name in {"TI2VidTwoStagesPipeline", "TI2VidTwoStagesHQPipeline"}:
        distilled_lora = models_dir / MODEL_CATALOG["ltx23_distilled_lora_384"]["filename"]
        args.extend(["--distilled-lora", str(distilled_lora), "0.8"])
    if pipeline_name != "TI2VidOneStagePipeline":
        args.extend(["--gemma-root", str(config.path("gemma_root"))])
    if mode == "image_to_video" and request.get("image_path"):
        args.extend(["--image-path", str(request["image_path"])])
    if request.get("lora_path"):
        args.extend(["--lora", str(request["lora_path"]), "--lora-scale", str(request.get("lora_scale", 1.0))])
    return args


def build_training_config(config: AppConfig, db: Database, request: dict[str, Any], job_dir: Path) -> Path:
    preset_id = request.get("preset") or config.section("defaults").get("training_preset")
    preset = TRAINING_PRESETS.get(str(preset_id), TRAINING_PRESETS["a100_character"])
    dataset_id = int(request["dataset_id"])
    assets = db.list_assets(dataset_id)
    manifest = job_dir / "dataset.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for asset in assets:
            if asset["media_type"] in {"image", "video"}:
                handle.write(json.dumps({"video": asset["path"], "caption": asset["caption"]}) + "\n")

    width = normalize_dimension(int(request.get("resolution") or preset["resolution"]))
    height = width if width <= 768 else normalize_dimension(round(width * 9 / 16))
    video_frames = int(request.get("frames") or 49)
    if (video_frames - 1) % 8:
        video_frames += 8 - ((video_frames - 1) % 8)
    has_images = any(asset["media_type"] == "image" for asset in assets)
    has_videos = any(asset["media_type"] == "video" for asset in assets)
    buckets = []
    if has_images:
        buckets.append(f"{width}x{height}x1")
    if has_videos:
        buckets.append(f"{width}x{height}x{video_frames}")
    model_path = config.path("models_dir") / MODEL_CATALOG["ltx23_dev_bf16"]["filename"]
    precomputed = job_dir / ".precomputed"
    steps = int(request.get("steps") or max(500, int(request.get("epochs") or preset["epochs"]) * 100))
    train_config = {
        "model": {
            "model_path": str(model_path),
            "text_encoder_path": str(config.path("gemma_root")),
            "training_mode": "lora",
            "load_checkpoint": request.get("resume_checkpoint"),
        },
        "lora": {
            "rank": int(request.get("rank") or preset["rank"]),
            "alpha": int(request.get("alpha") or preset["alpha"]),
            "dropout": float(request.get("dropout", 0.0)),
            "target_modules": ["to_k", "to_q", "to_v", "to_out.0"],
        },
        "training_strategy": {
            "name": "flexible",
            "video": {
                "is_generated": True,
                "latents_dir": "latents",
                "conditions": [{"type": "first_frame", "probability": 0.5}],
            },
            "audio": {"is_generated": False, "latents_dir": "audio_latents", "conditions": []},
        },
        "optimization": {
            "learning_rate": float(request.get("learning_rate") or preset["learning_rate"]),
            "steps": steps,
            "batch_size": int(request.get("batch_size") or preset["batch_size"]),
            "gradient_accumulation_steps": 1,
            "optimizer_type": "adamw8bit" if preset["target_vram_gb"] < 80 else "adamw",
            "scheduler_type": "linear",
            "enable_gradient_checkpointing": True,
        },
        "acceleration": {
            "mixed_precision_mode": "bf16",
            "quantization": "int8-quanto" if preset["target_vram_gb"] < 80 else None,
            "load_text_encoder_in_8bit": preset["target_vram_gb"] < 80,
        },
        "data": {
            "preprocessed_data_root": str(precomputed),
            "num_dataloader_workers": 2,
        },
        "validation": {
            "samples": [
                {
                    "prompt": f"{request.get('identity_token', 'CHARACTER_TOKEN')} cinematic medium shot",
                    "video_dims": [width, height, video_frames],
                    "frame_rate": 24.0,
                    "seed": 42,
                    "inference_steps": 20,
                }
            ],
            "interval": 100,
        },
        "checkpoints": {
            "output_dir": str(job_dir),
            "save_every_n_steps": 100,
        },
    }
    metadata = {
        "dataset_manifest": str(manifest),
        "resolution_buckets": ";".join(buckets),
        "identity_token": request.get("identity_token", "CHARACTER_TOKEN"),
        "caption_style": preset["caption_style"],
        "method": request.get("method") or preset["method"],
    }
    (job_dir / "ltxstudio_training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    path = job_dir / "train_lora.yaml"
    path.write_text(yaml.safe_dump(train_config, sort_keys=False), encoding="utf-8")
    return path


def build_training_commands(config: AppConfig, train_config: Path, request: dict[str, Any], job_dir: Path) -> list[list[str]]:
    runtime = config.section("runtime")
    uv = str(runtime.get("uv_bin", "uv"))
    metadata = json.loads((job_dir / "ltxstudio_training_metadata.json").read_text(encoding="utf-8"))
    model_path = config.path("models_dir") / MODEL_CATALOG["ltx23_dev_bf16"]["filename"]
    preprocess = [
        uv,
        "run",
        "python",
        "packages/ltx-trainer/scripts/process_dataset.py",
        metadata["dataset_manifest"],
        "--resolution-buckets",
        metadata["resolution_buckets"],
        "--model-path",
        str(model_path),
        "--text-encoder-path",
        str(config.path("gemma_root")),
        "--lora-trigger",
        str(request.get("identity_token", "CHARACTER_TOKEN")),
    ]
    train = [
        uv,
        "run",
        "python",
        "packages/ltx-trainer/scripts/train.py",
        str(train_config),
    ]
    return [preprocess, train]


class LtxRunner:
    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db

    def run_inference(self, job_id: int, request: dict[str, Any]) -> None:
        output_dir = self.config.path("outputs_dir") / f"job_{job_id}"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "output.mp4"
        command = build_inference_command(self.config, request, output_path)
        self.db.update_job(job_id, status="running", command=_quote(command))
        if self.config.dry_run:
            log = "Dry run enabled. Command prepared but not executed.\n" + _quote(command)
            output_path.write_text("Dry-run placeholder for generated video.", encoding="utf-8")
            self.db.update_job(job_id, status="completed", log=log, output_path=str(output_path))
            self.db.add_history(job_id, request.get("mode", "text_to_video"), request["prompt"], request, str(output_path))
            return
        self._run_subprocess(job_id, command, output_path)
        self.db.add_history(job_id, request.get("mode", "text_to_video"), request["prompt"], request, str(output_path))

    def run_training(self, job_id: int, request: dict[str, Any]) -> None:
        job_dir = self.config.path("loras_dir") / f"job_{job_id}"
        job_dir.mkdir(parents=True, exist_ok=True)
        train_config = build_training_config(self.config, self.db, request, job_dir)
        commands = build_training_commands(self.config, train_config, request, job_dir)
        self.db.update_job(job_id, status="running", command=_quote_many(commands), output_path=str(job_dir))
        if self.config.dry_run:
            log = "Dry run enabled. Training config and commands prepared but not executed.\n" + _quote_many(commands)
            self.db.update_job(job_id, status="completed", log=log, output_path=str(job_dir))
            return
        self._run_subprocesses(job_id, commands, job_dir)

    def _run_subprocess(self, job_id: int, command: list[str], output_path: Path) -> None:
        try:
            result = subprocess.run(
                command,
                cwd=str(self.config.path("ltx2_repo")),
                capture_output=True,
                text=True,
                check=False,
            )
            log = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
            status = "completed" if result.returncode == 0 else "failed"
            self.db.update_job(job_id, status=status, log=log, output_path=str(output_path))
        except Exception as exc:
            self.db.update_job(job_id, status="failed", log=str(exc), output_path=str(output_path))

    def _run_subprocesses(self, job_id: int, commands: list[list[str]], output_path: Path) -> None:
        logs: list[str] = []
        for command in commands:
            try:
                result = subprocess.run(
                    command,
                    cwd=str(self.config.path("ltx2_repo")),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                logs.append("$ " + _quote(command))
                logs.append(result.stdout or "")
                if result.stderr:
                    logs.append(result.stderr)
                if result.returncode != 0:
                    self.db.update_job(job_id, status="failed", log="\n".join(logs), output_path=str(output_path))
                    return
            except Exception as exc:
                logs.append(str(exc))
                self.db.update_job(job_id, status="failed", log="\n".join(logs), output_path=str(output_path))
                return
        self.db.update_job(job_id, status="completed", log="\n".join(logs), output_path=str(output_path))
