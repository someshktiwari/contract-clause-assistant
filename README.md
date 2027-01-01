# Contract Clause Assistant

A local-first Retrieval-Augmented Generation (RAG) service for automated vendor contract intake review. Evaluates pasted contract clauses against internal legal playbooks with hybrid retrieval, cross-encoder reranking, pre-LLM abstention, strict Pydantic structured outputs, and fail-closed citation verification.

## Architecture

```mermaid
flowchart LR
    A[POST /review] --> B[X-API-Key Auth &<br/>Injection Guard]
    B --> C[Hybrid Retrieval<br/>BGE-Small + BM25 + RRF]
    C --> D[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]
    D -->|score < -2.0| E[Pre-LLM Abstention<br/>0 tokens · ~47ms]
    D -->|score >= -2.0| F[LLM Structured Parse<br/>Tenacity Retries + ClauseReview]
    F --> G[Fail-Closed Safety Filter<br/>Citation & Escalation Invariants]
    G --> H[ReviewResponse +<br/>Structured JSON Telemetry]
```

### Tech Stack
- **API & Validation:** FastAPI, Pydantic v2 (`ClauseReview` structured decoding via `chat.completions.parse`)
- **Retrieval & Ranking (100% local, zero embedding API calls):**
  - Dense embeddings: `BAAI/bge-small-en-v1.5` (384-dim, asymmetric query prefixing, cosine HNSW in ChromaDB)
  - Lexical search: `rank-bm25` (`BM25Okapi`) fused via Reciprocal Rank Fusion (`k=60`)
  - Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Resilience & Observability:** `tenacity` exponential backoff (3 attempts on `429`/`5xx`/timeout with SDK `max_retries=0`), structured JSON logs, per-request token and shadow cost tracking.

## Repository Structure

```text
contract-clause-assistant/
├── app/
│   ├── config.py        # Env config, model defaults, abstention gates, shadow rates
│   ├── ingest.py        # Markdown heading-aware section chunker -> ChromaDB
│   ├── monitor.py       # Structured JSON event logger & shadow cost calculator
│   ├── prompts.py       # Untrusted-context system prompt, 1-shot example, enum contract
│   ├── safety.py        # X-API-Key auth, injection guard, fail-closed citation/escalation filter
│   ├── schemas.py       # Pydantic v2 request/response and ClauseReview contracts
│   ├── server.py        # FastAPI /health & /review with tenacity retries & telemetry
│   ├── store.py         # Persistent ChromaDB, dynamic BM25 cache, RRF, cross-encoder gate
│   └── evaluate.py      # Offline 3-mode ablation runner & live E2E evaluator
├── data/
│   ├── playbook/        # 5 multi-section legal playbooks (24 chunks)
│   └── evals/           # 25-case golden evaluation dataset (JSONL)
├── tests/
│   └── test_pipeline.py # 9 offline unit & API tests (mocked LLM)
└── scripts/
    └── release-check.sh # End-to-end release gate (pytest -> ingest -> ablation -> E2E)
```

---

## Measured Evaluation Results

Benchmarked against a **25-case golden dataset** (`data/evals/clause-review.jsonl`) covering 5 multi-section playbooks (`renewal`, `liability`, `data-processing`, `confidentiality`, `termination` — 24 heading-aware chunks):
- **18** typed playbook cases (`approved`, `needs_review`, `reject`)
- **2** unfiltered cross-playbook cases (`clause_type="other"` across all 24 chunks)
- **2** prompt-injection attacks (`HTTP 400`)
- **3** out-of-domain corporate policy clauses (must abstain pre-LLM with `prompt_tokens == 0`)

### 1. Offline 3-Mode Retrieval Ablation (23 non-injection cases)

| Retrieval Mode | Source@1 | Chunk Hit@1 | Chunk Hit@3 | MRR | OOD Abstention | False Abstentions | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` (BGE-small) | 100.0% | 60.0% | 100.0% | 0.750 | 33.3% (1/3) | 0 | 5 ms | 7 ms |
| `hybrid` (Dense + BM25 + RRF) | 100.0% | 75.0% | 95.0% | 0.854 | 33.3% (1/3) | 0 | 5 ms | 5 ms |
| **`hybrid_rerank` (+ MiniLM)** | **100.0%** | **85.0%** | **95.0%** | **0.904** | **100.0% (3/3)** | **0** | **19 ms** | **24 ms** |

**Key takeaway:** Adding BM25 + RRF lifted Chunk Hit@1 by **+15pp** (`60% -> 75%`) on exact legal terminology (`GDPR Art. 28`, `UK IDTA`, `CSV or JSON`). Adding the cross-encoder pushed Hit@1 to **85.0%** (`MRR 0.904`) and solved dense cosine clustering on corporate prose—taking pre-LLM abstention from **33.3% to 100.0%** with **0 false abstentions** for `+14 ms` p50 overhead.

### 2. End-to-End Live Service Run (`hybrid_rerank`)

| Metric | Measured Result |
| :--- | :--- |
| Golden Suite Pass Rate | **25 / 25 (100%)** |
| Unit & API Test Suite (`pytest`) | **9 / 9 passed** (offline, mocked LLM) |
| Prompt Injections Blocked | **2 / 2** (`HTTP 400`, `0` LLM tokens) |
| Pre-LLM Abstentions | **3 / 3** (`0` LLM tokens, **47 ms** p50) |
| LLM Review Latency | **2,135 ms** p50 / **5,189 ms** p95 |
| Total Run Cost (25 cases) | **17,056** input / **3,978** output tokens (**$0.015061** shadow cost, ~$0.0006/review) |

---

## Failure Modes Caught & Hardened

1. **Unfiltered nearest-neighbor noise (`clause_type="other"`):** Baseline Chroma always returned top-k chunks even for unrelated cafeteria, parking, and travel clauses, burning ~778 prompt tokens per noise request. Fixed with a cross-encoder abstention gate (`RERANK_MIN_SCORE=-2.0`), cutting out-of-domain cost to `0` tokens and `47 ms` p50.
2. **Enum drift under `json_object` mode:** After expanding playbooks with `## Escalation Triggers` and `## Hard Rejections`, the model occasionally echoed `"decision": "escalate"` or `"risk_level": "unacceptable"`, triggering `502` validation errors. Fixed by pairing explicit prompt enum contracts with token-level schema enforcement via `chat.completions.parse(..., response_format=ClauseReview)`.
3. **LLM literalism on escalation flags:** The model occasionally returned `escalate=False` on `unsupported` or `reject` clauses when the heading read "Hard Rejections" instead of "Escalation Triggers". Fixed with deterministic post-LLM invariants in `app/safety.py` enforcing `escalate=True` for every `unsupported`, `reject`, and `high`-risk outcome—plus fail-closed downgrade if any citation is missing or hallucinated.
4. **Stale Chroma collection handle across processes:** Running `app.ingest` out-of-process deleted and recreated the collection UUID on disk while the running FastAPI worker cached the old handle (`HTTP 500`). Fixed by resolving `get_collection()` dynamically and keying the in-memory BM25 cache on `(collection.id, count)`.

---

## Quickstart

### 1. Setup & Environment
```bash
uv sync --dev
cp .env.example .env
# Configure LLM_API_KEY, LLM_BASE_URL, CHAT_MODEL, APP_API_KEY in .env
```

### 2. Ingest Playbooks & Start API
```bash
uv run python -m app.ingest --playbook-dir data/playbook
uv run uvicorn app.server:app --reload
```

### 3. Sample Request
```bash
curl -X POST [http://127.0.0.1:8000/review](http://127.0.0.1:8000/review) \
  -H "Content-Type: application/json" \
  -H "X-API-Key: local-demo-key" \
  -d '{
    "clause_text": "This agreement renews automatically for two-year terms unless notice is given 90 days in advance.",
    "clause_type": "renewal",
    "vendor_name": "Acme Corp",
    "user_id": "reviewer-01"
  }'
```

### 4. Run Tests, Ablation, or Full Release Gate
```bash
# Offline unit & API tests (no LLM key needed)
uv run pytest -v

# Offline 3-mode retrieval ablation (no LLM key needed)
uv run python -m app.evaluate --ablation

# Full release gate (requires uvicorn running on 127.0.0.1:8000)
./scripts/release-check.sh
```
