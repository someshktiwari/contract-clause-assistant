#!/usr/bin/env bash
set -euo pipefail

echo "==> 1. Ingesting playbook..."
uv run python -m app.ingest --playbook-dir data/playbook

echo "==> 2. Checking /health..."
curl -sf http://127.0.0.1:8000/health | grep -q '"status":"ok"'
echo "Health OK"

echo "==> 3. Running evaluation suite..."
uv run python -m app.evaluate
