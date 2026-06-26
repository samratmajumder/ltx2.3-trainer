# LTX Studio

An integrated WebUI for running LTX-2.3 video inference and character LoRA training on an Ubuntu GPU VPS or WSL machine.

This first scaffold is intentionally direct:

- FastAPI service with config-file password auth.
- Local SQLite storage for datasets, jobs, and generation history.
- WebUI for model download status, uploads, caption review, training presets, generation, and history clearing.
- Configurable annotation: quick template captions by default, or an external captioning command per image/video.
- Hardware-aware recommendations for RTX 3060 12 GB, RTX A4000 16 GB, and A100/H100-style training machines.
- Official LTX-2.3 oriented runner commands for `ltx-pipelines` inference and `ltx-trainer` preprocessing/training.

## Quick Start

```bash
bash scripts/install_ubuntu.sh
```

Edit `config.yaml`:

```yaml
security:
  password: "your-password"
  session_secret: "a-long-random-string"

runtime:
  dry_run: false

annotation:
  mode: "command"
  command_template: "python /opt/captioner/caption.py --image {path} --identity {identity_token}"
```

Run the app:

```bash
source .venv/bin/activate
python -m ltxstudio
```

Open `http://SERVER_IP:7860`.

Optional systemd service:

```bash
sudo bash scripts/install_systemd.sh
```

## Hardware Targets

For inference on an RTX 3060 12 GB, start with:

- `DistilledPipeline`
- `ltx-2.3-22b-distilled-1.1`
- `fp8-cast`
- 704x384 to 768x448
- 5 seconds for iteration

For inference on an RTX A4000 16 GB, start with:

- `TI2VidOneStagePipeline` or distilled two-stage when memory allows
- `fp8-cast`
- 960x544
- 5 seconds for iteration

For character LoRA training, prefer A100/H100 80 GB when available:

- Full trainable `ltx-2.3-22b-dev.safetensors`
- Gemma text encoder locally available
- Rank 128, alpha 128 as a first high-likeness run
- Mixed image and video datasets with reviewed captions
- Multiple preprocessing buckets if mixing stills and clips

## Dataset Notes

Upload image/video files with optional `.txt` captions that share the media filename. The app imports existing captions and lets you edit missing ones in the UI. The annotate button fills missing captions with either the configured external captioner or a simple identity-token fallback.

Caption style matters for character similarity. Use a stable identity token, then describe persistent identity features separately from clothing, pose, and scene. Example:

```text
CHARACTER_TOKEN, adult woman with oval face, short black hair, warm brown eyes, wearing a blue jacket, sitting at a cafe table, natural daylight, medium close-up.
```

## Model Files

The app tracks these LTX-2.3 files:

- `ltx-2.3-22b-dev.safetensors`
- `ltx-2.3-22b-distilled-1.1.safetensors`
- `ltx-2.3-spatial-upscaler-x2-1.1.safetensors`
- `ltx-2.3-spatial-upscaler-x1.5-1.0.safetensors`
- `ltx-2.3-temporal-upscaler-x2-1.0.safetensors`
- `ltx-2.3-22b-distilled-lora-384-1.1.safetensors`

You also need the Gemma text encoder under `paths.gemma_root`.

## Current Runner Boundary

`runtime.dry_run: true` prepares commands, manifests, and training configs without launching GPU workloads. Set it to `false` after:

- NVIDIA driver and CUDA are visible via `nvidia-smi`.
- `vendor/LTX-2` installed successfully with `uv sync`.
- Required model checkpoints and Gemma assets are present.

The generated training workflow runs:

```bash
uv run python packages/ltx-trainer/scripts/process_dataset.py ...
uv run python packages/ltx-trainer/scripts/train.py ...
```

The generated inference workflow runs executable `ltx_pipelines` modules such as:

```bash
uv run python -m ltx_pipelines.ti2vid_two_stages ...
```

## Development Check

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```
