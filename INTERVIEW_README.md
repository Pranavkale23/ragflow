# Interview Preparation Guide: Automated RAG & AI Feature Store Pipeline

Use this guide to explain the architecture, engineering trade-offs, failure modes, and FinOps metrics of this project during **Data Engineering**, **AI Platform**, and **MLOps** interviews.

---

## 1. 30-Second Elevator Pitch

> *"I built an automated RAG & AI Feature Store pipeline in **Python, Apache Airflow, OpenAI, and PostgreSQL (`pgvector`)** that continuously ingests unstructured SaaS documentation, support tickets, and changelogs for an AI support bot. To prevent the bot from hallucinating on outdated policies and to control OpenAI API spend, I engineered a **SHA-256 Change Data Capture (CDC)** layer that skips unchanged documents, atomically replaces chunks for updated documents, tombstones deleted documents, scrubs customer PII before embedding, and logs per-call token and USD costs into PostgreSQL."*

---

## 2. End-to-End Pipeline Walkthrough

1. **Extraction (`src/pipeline/connectors/`)**
   - `SaaSDocsConnector` pulls Markdown/HTML docs from local directories and live HTTP URLs (`httpx` + `BeautifulSoup`).
   - `SupportTicketsConnector` ingests JSON feeds / REST API ticket threads with status, priority, and verified resolutions.
   - `ChangelogConnector` parses versioned Markdown release notes (`vX.Y.Z`) and RSS/Atom feeds.
   - Every connector normalizes data into a typed `SourceDocument` with a deterministic `external_id` (e.g., `doc:rate_limits.md`, `ticket:SUP-1042`, `changelog:v2.4.0`).

2. **Cleaning, PII Redaction & Hashing (`src/pipeline/processing/cleaner.py`)**
   - Strips non-content HTML tags (`<nav>`, `<footer>`, `<script>`, `<style>`, `<aside>`).
   - Redacts sensitive customer PII (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_TOKEN]`) **before** chunks ever reach OpenAI or the vector store.
   - Computes a deterministic **SHA-256 `content_hash`** over the normalized title, cleaned text, and tracked metadata (`status`, `version`, `severity`, `category`).

3. **Change Data Capture (`src/pipeline/sync/cdc.py`)**
   - `CDCPlanner.build_plan()` diffs the incoming snapshot against the `documents` registry in PostgreSQL and classifies each record:
     - **`NEW`**: Not in `documents` → chunk, embed, insert doc (`version = 1`) + chunks.
     - **`UPDATED`**: `content_hash` changed (or a previously `deleted` doc reappeared) → increment `version`, atomically delete old rows in `document_chunks`, embed & insert fresh chunks.
     - **`UNCHANGED`**: `content_hash` matches → skip chunking & OpenAI embedding completely (`$0` API cost) and record `tokens_saved_estimate`.
     - **`DELETED`**: Active in DB but missing from upstream snapshot → set `status = 'deleted'`, set `deleted_at`, and physically delete its rows from `document_chunks`.

4. **Token-Aware Chunking & Embedding (`src/pipeline/processing/chunker.py`, `src/pipeline/llm/embeddings.py`)**
   - `TokenAwareChunker` splits by Markdown section headings first, then windows long sections using `tiktoken` (`cl100k_base`, default `450` tokens, `60`-token overlap) so chunks never break mid-token or exceed embedding limits.
   - `EmbeddingService` batches chunks (size `64`) to OpenAI `text-embedding-3-small` (`1536` dimensions) and records exact `usage.total_tokens`.

5. **Vector Feature Store & Audit Tables (`sql/init_pgvector.sql`)**
   - `documents`: Source of truth for `external_id`, `content_hash`, `version`, `status` (`active` | `deleted`), and `deleted_at`.
   - `document_chunks`: Stores `VECTOR(1536)` with an **HNSW cosine index** (`vector_cosine_ops`) and `ON DELETE CASCADE` FK to `documents(id)`.
   - `sync_runs`: Tracks per-run CDC counts (`docs_new`, `docs_updated`, `docs_unchanged`, `docs_deleted`), chunks written/removed, tokens used, and tokens saved.
   - `api_cost_logs`: Granular FinOps ledger logging `run_id`, `operation_type` (`embedding` | `chat`), `model`, `prompt_tokens`, `completion_tokens`, `total_tokens`, and `cost_usd`.

6. **Orchestration & Serving (`dags/`, `src/bot/`, `src/dashboard/`)**
   - **Airflow**: `rag_feature_store_hourly_ingestion` (`@hourly`) runs schema check → parallel source syncs (`saas_docs`, `support_tickets`, `changelogs`) → audit summary; `rag_feature_store_daily_reconcile_and_cost_audit` (`@daily`) reports active/deleted hygiene and total spend.
   - **AI Support Bot (`SupportBotService`)**: Embeds the user query, runs similarity search strictly joining `WHERE d.status = 'active'`, generates a cited answer via `gpt-4o-mini`, and logs both query embedding + chat completion costs.
   - **Interfaces**: FastAPI REST API (`src/bot/api.py`) + 3-tab Streamlit Dashboard (`src/dashboard/app.py`).

---

## 3. Key Architecture Decisions & Trade-Offs (How to Defend Your Design)

| Decision | What I Built | Trade-Off & Why |
|---|---|---|
| **Storage Engine** | PostgreSQL + `pgvector` (HNSW) | Keeps relational CDC state (`documents`), vector embeddings (`document_chunks`), and FinOps logs (`api_cost_logs`) in **one ACID database**. Eliminates cross-system drift that happens when Pinecone + Postgres get out of sync during partial failures. |
| **Change Detection** | Content-based SHA-256 hashing | Upstream `updated_at` timestamps are often unreliable or missing in scraped HTML/changelogs. Hashing cleaned text guarantees idempotency and catches silent edits. |
| **Deletion Handling** | Tombstone `documents` + hard-delete `document_chunks` | Preserves audit history (`deleted_at`, `version`) and supports clean re-activation if a doc returns, while ensuring vector search never returns deleted chunks. |
| **PII Scrubbing** | Regex redaction before hashing/embedding | Prevents customer emails, phone numbers, and API keys from support tickets from leaking into OpenAI APIs or LLM chat responses. |
| **Chunking** | Heading-aware + `tiktoken` sliding window | Fixed-character splitting cuts code blocks and Markdown sections randomly; token-bounded splitting keeps context coherent and predictable for OpenAI context budgets. |
| **Dual Backend / Mock Mode** | `PgVectorStore` + `SQLiteFeatureStore`, `openai` + `mock` | Production runs on Postgres/`pgvector` + OpenAI; local CI/unit tests run in ~2.5s with zero external credentials or Docker dependencies. |

---

## 4. Common Interview Questions & Strong Answers

### Q1: How do you guarantee the AI bot never answers using outdated or deleted documentation?
**Answer:** Two mechanisms work together:
1. **Atomic replacement on update**: In `PgVectorStore.upsert_document_with_chunks()`, inside a single database transaction, we update the `documents` row (`version + 1`, new `content_hash`), delete all prior rows in `document_chunks` for that `document_id`, and insert the new chunks.
2. **Hard chunk deletion + active filter on delete**: When a document disappears from the upstream snapshot, `mark_documents_deleted()` deletes its vectors from `document_chunks` and sets `status = 'deleted'`. Every retrieval query in `search_similar_chunks()` also enforces `INNER JOIN documents d ... WHERE d.status = 'active'`.

### Q2: Why use Apache Airflow instead of a simple cron job or FastAPI background task?
**Answer:** Airflow gives us **DAG-level dependency orchestration, parallel source extraction, automatic retries with backoff (`retries=2, retry_delay=2m`), `max_active_runs=1` concurrency protection**, and operational visibility into task durations/failures. If `support_tickets` API rate-limits during a run, Airflow retries just that task without re-running `saas_docs` or `changelogs`.

### Q3: How does your pipeline stay idempotent if an Airflow task crashes halfway through and retries?
**Answer:**
- `documents` has `UNIQUE (source_type, external_id)` and `upsert_document_with_chunks()` runs per-document DB transactions.
- If 5 out of 10 documents succeed before a crash, those 5 already have the updated `content_hash` committed. On retry, `CDCPlanner` marks those 5 as `UNCHANGED` (skipping OpenAI calls) and processes only the remaining 5.
- `sync_runs` uses `ON CONFLICT (run_id) DO UPDATE` so retries update the same audit row cleanly.

### Q4: How do you control and monitor LLM / embedding API costs?
**Answer:**
1. **Prevention via CDC**: Unchanged documents are skipped via SHA-256 comparison, and we quantify the savings (`tokens_saved_estimate`).
2. **Per-call FinOps ledger**: `CostTracker.record_usage()` computes USD cost using `MODEL_PRICING_PER_1M` for both `embedding` (`text-embedding-3-small` at `$0.02 / 1M` tokens) and `chat` (`gpt-4o-mini` at `$0.15` input / `$0.60` output per `1M` tokens) and writes every call to `api_cost_logs`.
3. **Observability**: Exposed via `GET /metrics/costs`, the Streamlit Cost Analytics tab, and the daily Airflow audit DAG.

### Q5: Why HNSW over IVFFlat in `pgvector`?
**Answer:** **HNSW** builds a multi-layer navigable small-world graph incrementally as vectors are inserted, requiring no upfront training step (`k-means` clustering) and handling incremental updates/deletions gracefully with high recall-vs-latency performance. IVFFlat requires an initial dataset before building centroids and degrades if the data distribution shifts significantly over time.

### Q6: What happens if you upgrade the embedding model (e.g., `text-embedding-3-small` → `text-embedding-3-large` or change `1536` dims)?
**Answer:** Vector spaces across different models are incompatible. In production, you cannot mix vectors from two models in the same column. To handle that cleanly, I would either add an `embedding_model` column / shadow table (`document_chunks_v2`), run a backfill DAG to re-embed all active docs, and atomically swap the view/table alias—or store `embedding_model` in `documents` so CDC triggers re-embedding when the configured model changes.

### Q7: What is an edge case with your deletion detection (`OpenPrune` / snapshot diffing)?
**Answer:** Snapshot-based deletion assumes the connector returned a **complete** snapshot of the upstream source. If an upstream API suffers a transient partial failure and returns an empty list, naive diffing would mark all documents as deleted!
- **Mitigation**: Exceptions during `fetch_documents()` abort the run before CDC pruning (`sync_connector` records `status='failed'` and preserves existing vectors). In production at scale, I would also add a **blast-radius circuit breaker** (e.g., halt auto-deletion and alert if `deleted_docs > 20%` of active docs in a single run).

### Q8: How would you scale this pipeline from thousands of documents to 10M+ chunks?
**Answer:**
- **Ingestion**: Decouple extraction from embedding via a message queue (Kafka / NATS / SQS) and shard Airflow tasks by source partition or cursor window instead of full snapshots.
- **Storage**: Partition `document_chunks` by `source_type` or tenant ID in PostgreSQL (or migrate vectors to a dedicated distributed vector store like Qdrant/Pinecone while keeping Postgres as the CDC metadata catalog).
- **Retrieval**: Add **hybrid search** (PostgreSQL `tsvector` BM25 + `pgvector` cosine similarity fused with Reciprocal Rank Fusion) and metadata pre-filtering before vector scoring.

### Q9: How would you evaluate RAG answer quality in production?
**Answer:** Track retrieval and generation separately:
- **Retrieval**: Measure `Recall@K` and `MRR` against a golden Q&A benchmark dataset built from resolved support tickets.
- **Generation**: Run automated LLM-as-a-judge / RAGAS checks for **Faithfulness** (grounded in retrieved chunks, no hallucination) and **Answer Relevance**, plus user thumbs-up/down feedback linked to `query_id`.

---

## 5. 2-Minute Live Demo Flow for Interviews

Run these commands to demonstrate the project live without needing external services:

```bash
# 1. Run the automated test suite (connectors, PII redaction, chunking, CDC, cost tracking, FastAPI)
pytest -v

# 2. Run the interactive CDC simulation (loads 3 docs -> updates 1 -> deletes 1 -> verifies zero stale context)
python -m scripts.simulate_cdc_demo

# 3. Launch the local API + Streamlit dashboard (set STORE_BACKEND=sqlite and EMBEDDING_PROVIDER=mock in .env for offline demo, or use real OpenAI + pgvector via Docker)
uvicorn src.bot.api:app --port 8000
streamlit run src/dashboard/app.py
```

When showing the **Streamlit UI** (`http://localhost:8501`):
1. Open **CDC & Document Freshness** → click **Run Incremental CDC Sync Now** → point out `version`, `content_hash`, and `active` vs `deleted` status.
2. Open **AI Support Bot** → ask *"How do webhook retries work?"* or *"What changed in v2.4.0?"* → highlight inline citations with document versions and query cost.
3. Open **Token & API Cost Analytics** → highlight total USD spend, model breakdown, and **Tokens Saved by CDC**.

---

## 6. Resume Bullet Points You Can Use

- **Automated RAG & AI Feature Store Pipeline** (*Python, Apache Airflow, OpenAI API, PostgreSQL/pgvector, FastAPI, Streamlit*)
  - Architected an hourly **Apache Airflow** ingestion pipeline extracting SaaS documentation, support tickets, and changelogs, stripping HTML boilerplate, redacting customer PII, and generating token-bounded chunks (`tiktoken`) for **PostgreSQL (`pgvector`)** with HNSW cosine indexing.
  - Engineered **SHA-256 Change Data Capture (CDC)** to detect new, modified, unchanged, and deleted documents—atomically purging stale vector chunks to eliminate outdated LLM responses while skipping unchanged docs to reduce embedding API token spend.
  - Built a FinOps **token & USD cost tracking** layer (`api_cost_logs`) and a grounded **FastAPI + Streamlit** AI support bot surfacing inline citations, CDC freshness audits, and per-model spend analytics.
