#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYINSTALLER_CONFIG_DIR="$ROOT_DIR/build/pyinstaller_cache"

echo "==> Empaquetando RadioProcessor.app para macOS..."
.venv/bin/pyinstaller --noconfirm --clean radio_processor.spec

APP_PATH="$ROOT_DIR/dist/RadioProcessor.app"
if [ ! -d "$APP_PATH" ]; then
  echo "Error: no se generó $APP_PATH" >&2
  exit 1
fi

echo "==> Verificando FFmpeg empaquetado dentro de RadioProcessor.app..."
"$APP_PATH/Contents/Frameworks/bin/ffmpeg" -version | head -n 2
"$APP_PATH/Contents/Frameworks/bin/ffprobe" -version | head -n 2

echo "==> Listo: $APP_PATH"
