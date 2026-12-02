#!/usr/bin/env bash
set -e

MODEL_NAME="${MODEL_NAME:-faces-model}"
PORT="${PORT:-8501}"

tensorflow_model_server \
  --port=8500 \
  --rest_api_port=8599 \
  --model_name="${MODEL_NAME}" \
  --model_base_path="/models/${MODEL_NAME}" &

exec python3 /app/cors_proxy.py --port "${PORT}" --target "http://127.0.0.1:8599"
