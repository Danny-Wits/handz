#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="$ROOT_DIR/backend/.venv/bin/python"

if [ ! -x "$VENV_PY" ]; then
  echo "[handz] Creating Python virtualenv and installing backend dependencies..."
  python3 -m venv "$ROOT_DIR/backend/.venv"
  "$ROOT_DIR/backend/.venv/bin/pip" install -r "$ROOT_DIR/backend/requirements.txt"
fi

if [ ! -f "$ROOT_DIR/backend/artifacts/mnist_mlp.joblib" ]; then
  echo "[handz] Training MNIST model with scikit-learn..."
  (cd "$ROOT_DIR/backend" && "$VENV_PY" train.py)
fi

echo "[handz] Starting FastAPI backend on http://127.0.0.1:8000"
(cd "$ROOT_DIR/backend" && "$VENV_PY" -m uvicorn server:app --host 127.0.0.1 --port 8000 --ws none) &
BACK_PID=$!

cleanup() {
  echo "[handz] Shutting down..."
  kill "$BACK_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[handz] Starting Vite frontend on http://127.0.0.1:5173"
cd "$ROOT_DIR/frontend" && npm run dev
