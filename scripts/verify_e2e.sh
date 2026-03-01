#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python not found at $PYTHON_BIN. Set PYTHON_BIN or create .venv first." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "docker is required for local Endee verification." >&2
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required for local Endee verification." >&2
  exit 1
fi

export PYTHONPATH="${PYTHONPATH:-src}"
export ENDEE_BASE_URL="${ENDEE_BASE_URL:-http://127.0.0.1:8080/api/v1}"
export ENDEE_INDEX="${ENDEE_INDEX:-internship_docs}"
export EMBEDDING_LOCAL_FILES_ONLY="${EMBEDDING_LOCAL_FILES_ONLY:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

DB_PATH="${DB_PATH:-data/semantic_search_verify.db}"
DATA_PATH="${DATA_PATH:-data/docs.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_EVENTS="${MAX_EVENTS:-1000}"

echo "[1/7] Running unit tests..."
"$PYTHON_BIN" -m unittest discover -s tests -p "test_*.py"

echo "[2/7] Starting local Endee..."
docker rm -f endee-local >/dev/null 2>&1 || true
docker run -d --name endee-local -p 8080:8080 endeeio/endee-server >/dev/null

echo "[3/7] Waiting for Endee health..."
for _ in {1..30}; do
  if curl -fsS "$ENDEE_BASE_URL/index/list" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
if ! curl -fsS "$ENDEE_BASE_URL/index/list" >/dev/null 2>&1; then
  echo "Endee is not reachable at $ENDEE_BASE_URL" >&2
  exit 1
fi

echo "[4/7] Preparing verification DB at $DB_PATH..."
rm -f "$DB_PATH"
"$PYTHON_BIN" -m semantic_search.cli init-db --db-path "$DB_PATH"

echo "[5/7] Syncing source and enqueueing events..."
"$PYTHON_BIN" -m semantic_search.cli sync-source --data-path "$DATA_PATH" --db-path "$DB_PATH" --enqueue

echo "[6/7] Running ingestion worker..."
"$PYTHON_BIN" -m semantic_search.cli run-worker --db-path "$DB_PATH" --batch-size "$BATCH_SIZE" --max-events "$MAX_EVENTS"

echo "[7/7] Running semantic search checks..."
"$PYTHON_BIN" -m semantic_search.cli search "remote work policy" --top-k 5
"$PYTHON_BIN" -m semantic_search.cli search "leave accrual" --category HR --top-k 5

echo "Verification completed successfully."
