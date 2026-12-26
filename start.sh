#!/usr/bin/env bash
# Запуск ассистента «Нейросаня» (macOS / Linux). Из терминала: ./start.sh
set -u
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "Не найден uv — установите: https://docs.astral.sh/uv/getting-started/installation/"
  exit 1
fi

if [ ! -f config.toml ]; then
  cp config.example.toml config.toml
  echo "Создан config.toml из примера."
fi

exec uv run --extra all voice-assistant -c config.toml run
