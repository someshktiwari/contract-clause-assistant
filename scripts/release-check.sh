#!/usr/bin/env bash
set -euo pipefail

echo "==> 1. Running unit & API test suite..."
uv run pytest -v

echo "==> 2. Ingesting multi-section playbooks..."
uv run python -m app.ingest --playbook-dir data/playbook

echo "==> 3. Running offline 3-mode retrieval ablation..."
uv run python -m app.evaluate --ablation

echo "==> 4. Checking /health..."
curl -sf http://127.0.0.1:8000/health | grep -q '"status":"ok"'
echo "Health OK"

echo "==> 5. Running 25-case live E2E evaluation (hybrid_rerank)..."
uv run python -m app.evaluate --mode hybrid_rerank --delay 1.0
