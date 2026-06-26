#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

if ! command -v git >/dev/null 2>&1; then
  echo "git is required."
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required."
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv python install 3.12
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

mkdir -p data/models data/uploads data/outputs data/loras vendor

if [ ! -f config.yaml ]; then
  cp config.example.yaml config.yaml
  echo "Created config.yaml. Edit security.password and security.session_secret before exposing the app."
fi

if [ ! -d vendor/LTX-2/.git ]; then
  git clone https://github.com/Lightricks/LTX-2.git vendor/LTX-2
fi

(
  cd vendor/LTX-2
  uv sync
)

echo
echo "Install complete."
echo "Run: source .venv/bin/activate && python -m ltxstudio"
echo "Open: http://SERVER_IP:7860"
echo "Optional service: sudo bash scripts/install_systemd.sh"
