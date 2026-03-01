# Semantic Search Platform

## Project Overview & Problem Statement
Teams often have scattered internal documents (policies, onboarding guides, security notes) that are difficult to find with keyword search. This project builds a semantic search system so users can retrieve the most relevant documents by meaning rather than exact keywords.

**Goal:** Provide fast, accurate semantic search over internal documents using Endee as the vector database.

## Use Case
A user asks a natural‑language query like “what are the rules for remote work?” and the system retrieves the most relevant policy document even if the exact words don’t match.

## System Design & Technical Approach
High‑level flow:

```
JSONL dataset -> Embeddings -> Endee Index -> Query Embedding -> Endee Vector Search -> Results
```

Key components:
- **Dataset loader** reads JSONL documents.
- **Embedding model** converts text into vectors using Sentence‑Transformers.
- **Pluggable search backend** layer uses a backend registry and supports Endee now.
- **Service layer** (`SearchService`, `DatasetIngestionService`, `ProductionIngestionService`) keeps workflows modular.
- **Payload builder** centralizes document->vector payload mapping for all ingestion paths.

## How Endee Is Used
- Create or reuse an Endee index with a fixed dimension.
- Upsert vectors with metadata (`title`, `text`, `tags`, `category`).
- Query the index using vector similarity with optional filters (e.g., category or tag).

## Project Structure
```
data/docs.jsonl                 # Sample dataset
src/semantic_search/            # Core logic
  backends/                     # Search backend abstraction + implementations
    base.py                     # Backend protocols
    endee.py                    # Endee backend implementation
    factory.py                  # Backend registry + resolver
  config.py                     # Env settings
  dataset.py                    # JSONL loader
  embedder.py                   # Sentence‑Transformers wrapper
  endee_client.py               # Backward-compatible Endee alias
  payloads.py                   # Shared vector payload builder
  ingest.py                     # Dataset ingestion service + wrapper
  search.py                     # Search service + wrapper
  utils.py                      # Console output helpers
  cli.py                        # CLI entrypoint
scripts/sample_queries.txt      # Example queries
tests/                          # Unit tests
```

## Setup
1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -U pip
   pip install -e .
   ```

2. Configure environment variables (copy and edit):
   ```bash
   cp .env.example .env
   ```
   - `ENDEE_TOKEN` is optional if your Endee instance does not require auth.
   - `ENDEE_BASE_URL` can point to a hosted or local Endee service.
   - `SEARCH_BACKEND=endee` is the default backend.

## Run
1. **Ingest the dataset**
   ```bash
   semantic-search-platform ingest --data-path data/docs.jsonl
   ```

2. **Run a search**
   ```bash
   semantic-search-platform search "remote work policy" --top-k 5
   ```

3. **Filtered search**
   ```bash
   semantic-search-platform search "leave accrual" --category HR
   ```

## Example Queries
- “how to rotate api keys”
- “remote work policy rules”
- “what are the code review requirements”

## Notes
- The embedding model can be swapped via `EMBEDDING_MODEL` in `.env`.
- The index name can be customized via `ENDEE_INDEX`.
- For restricted/offline environments, set:
  - `EMBEDDING_LOCAL_FILES_ONLY=1`
  - `HF_HUB_OFFLINE=1`
  - `TRANSFORMERS_OFFLINE=1`

## Extending to Future Backends
This project is structured to add new vector providers with minimal changes:
1. Implement a backend class that satisfies `SearchBackend` in `src/semantic_search/backends/base.py`.
2. Register it in `src/semantic_search/backends/factory.py` via `DEFAULT_BACKEND_REGISTRY.register("your_backend", builder)`.
3. Set `SEARCH_BACKEND=your_backend` in `.env`.

## Run Tests
```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
```

## End-to-End Verification (Local)
Run this full flow from the project root to verify setup, tests, ingestion, and search:

One-command wrapper:

```bash
./scripts/verify_e2e.sh
```

Optional overrides:
- `PYTHON_BIN` (default `.venv/bin/python`)
- `ENDEE_BASE_URL` (default `http://127.0.0.1:8080/api/v1`)
- `DB_PATH` (default `data/semantic_search_verify.db`)
- `DATA_PATH` (default `data/docs.jsonl`)
- `BATCH_SIZE` (default `32`)
- `MAX_EVENTS` (default `1000`)
- `EMBEDDING_LOCAL_FILES_ONLY` / `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` (default `1`)

```bash
# 1) Activate environment and install project
source .venv/bin/activate
pip install -e .

# 2) Start local Endee server
docker rm -f endee-local >/dev/null 2>&1 || true
docker run -d --name endee-local -p 8080:8080 endeeio/endee-server

# 3) Configure local backend (if not already set)
cp .env.example .env
# Ensure .env contains:
# SEARCH_BACKEND=endee
# ENDEE_BASE_URL=http://127.0.0.1:8080/api/v1
# ENDEE_INDEX=internship_docs

# 4) Optional: verify Endee is reachable
curl -sS -i -H "accept: application/json" http://127.0.0.1:8080/api/v1/index/list | sed -n '1,40p'

# 5) Run all unit tests in tests/
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"

# 6) Ingest documents
semantic-search-platform ingest --data-path data/docs.jsonl

# 7) Run semantic search checks
semantic-search-platform search "remote work policy" --top-k 5
semantic-search-platform search "leave accrual" --category HR
```

## Production-Style Ingestion Flow (Recommended)
This project now includes a practical production-like pipeline:
- **Source of truth DB**: SQLite (`data/semantic_search.db`)
- **Event queue**: `ingestion_events` table
- **Worker**: consumes queued events and upserts vectors into Endee

Run the flow:

```bash
source .venv/bin/activate
pip install -e .

# Start Endee locally
docker rm -f endee-local >/dev/null 2>&1 || true
docker run -d --name endee-local -p 8080:8080 endeeio/endee-server

# Sync source documents into DB and enqueue ingestion events
semantic-search-platform init-db --db-path data/semantic_search.db
semantic-search-platform sync-source --data-path data/docs.jsonl --db-path data/semantic_search.db --enqueue

# Worker processes queue and indexes into Endee
semantic-search-platform run-worker --db-path data/semantic_search.db --batch-size 32 --max-events 1000

# Search indexed content
semantic-search-platform search "work from abroad policy" --top-k 5
semantic-search-platform search "password policy" --category Security --top-k 5
```
