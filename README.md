# Automated RAG & AI Feature Store Pipeline

An end-to-end **Data Engineering & AI Context Pipeline** built with **Python, Apache Airflow, OpenAI Embeddings, PostgreSQL (`pgvector`), FastAPI, and Streamlit**.

It continuously ingests unstructured **SaaS documentation**, **support tickets**, and **changelogs**, scrubs PII, chunks content by token boundaries, tracks **Change Data Capture (CDC)** state so updated or deleted documents never poison LLM answers, logs exact **OpenAI token & USD costs**, and powers a grounded **AI Support Bot**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Upstream SaaS Sources"]
        Docs["SaaS Docs<br/>(Markdown / HTML / URLs)"]
        Tickets["Support Tickets<br/>(JSON / REST API)"]
        Changelog["Changelogs<br/>(Markdown / RSS XML)"]
    end

    subgraph Airflow["Apache Airflow (Hourly & Daily DAGs)"]
        Extract["Extract Connectors"]
        Clean["Clean & Redact PII"]
        CDC["CDC Hash Diffing<br/>(NEW / UPDATED / UNCHANGED / DELETED)"]
        Chunk["tiktoken Section Chunker"]
        Embed["OpenAI Embeddings<br/>(text-embedding-3-small)"]
    end

    subgraph Postgres["PostgreSQL + pgvector Feature Store"]
        Reg[("documents<br/>(version, content_hash, status)")]
        Vec[("document_chunks<br/>(VECTOR(1536) + HNSW index)")]
        Audit[("sync_runs & api_cost_logs<br/>(tokens, USD cost, CDC savings)")]
    end

    subgraph Serving["AI Support Bot & Observability"]
        API["FastAPI Service<br/>(/ask, /sync/trigger, /metrics)"]
        UI["Streamlit Dashboard<br/>(Bot, CDC Monitor, Cost Analytics)"]
    end

    Docs --> Extract
    Tickets --> Extract
    Changelog --> Extract
    Extract --> Clean --> CDC
    CDC -->|NEW or UPDATED| Chunk --> Embed --> Vec
    CDC -->|DELETED| Reg
    CDC -->|UNCHANGED| Audit
    Reg --- Vec
    Embed --> Audit
    Vec --> API
    Reg --> API
    Audit --> UI
    API --> UI
```

---

## Key Engineering Features

- **Multi-Source Connectors (`src/pipeline/connectors/`)**:
  - `SaaSDocsConnector`: Scrapes live HTML/Markdown URLs (`httpx` + `BeautifulSoup`) and local doc trees.
  - `SupportTicketsConnector`: Ingests structured/unstructured support ticket feeds & REST APIs.
  - `ChangelogConnector`: Parses versioned Markdown release notes and RSS/Atom feeds.
- **Data Hygiene & PII Redaction (`src/pipeline/processing/`)**:
  - Strips HTML `<nav>`, `<footer>`, `<script>`, and boilerplate tags.
  - Redacts customer emails, phone numbers, and API/Bearer tokens before embedding.
  - Token-bounded, section-aware chunking via `tiktoken` (`cl100k_base`) with configurable overlap.
- **Change Data Capture (CDC) & Zero Stale Context (`src/pipeline/sync/cdc.py`)**:
  - Computes deterministic **SHA-256** content hashes per document.
  - **NEW**: Chunks, embeds, and inserts into `pgvector`.
  - **UPDATED**: Atomically purges old chunks for `document_id`, increments `version`, and indexes fresh embeddings.
  - **UNCHANGED**: Skips OpenAI embedding calls entirely (`$0` cost) and records `tokens_saved_estimate`.
  - **DELETED**: Tombstones the document (`status = 'deleted'`, `deleted_at`) and deletes all associated vectors so the AI support bot never answers from stale/removed docs.
- **Token & API Cost Observability (`src/pipeline/llm/cost_tracker.py`)**:
  - Logs prompt tokens, completion tokens, total tokens, and calculated USD spend per embedding batch and chat query to `api_cost_logs`.
- **Apache Airflow Orchestration (`dags/`)**:
  - `rag_feature_store_hourly_ingestion`: `@hourly` TaskFlow DAG running parallel source syncs and publishing audit metrics.
  - `rag_feature_store_daily_reconcile_and_cost_audit`: `@daily` governance & cost audit DAG.
- **AI Support Bot & Dashboard (`src/bot/`, `src/dashboard/`)**:
  - FastAPI REST API + 3-tab Streamlit UI (AI Support Bot with inline citations, CDC Document Freshness Monitor, and Token/Cost Analytics).

---

## Project Structure

```text
├── dags/
│   ├── rag_feature_store_dag.py      # Hourly TaskFlow ingestion DAG
│   └── reconcile_deletions_dag.py    # Daily governance & cost audit DAG
├── data/sample_sources/              # Sample SaaS docs, tickets, and changelogs
├── scripts/
│   ├── run_sync.py                   # CLI trigger for incremental CDC sync
│   └── simulate_cdc_demo.py          # Interactive CDC update/delete demo
├── sql/
│   ├── 00_init_databases.sh          # Docker Postgres bootstrap
│   └── init_pgvector.sql             # pgvector extension, HNSW index & audit tables
├── src/
│   ├── config.py                     # Pydantic settings
│   ├── pipeline/
│   │   ├── connectors/               # SaaS docs, tickets, changelogs
│   │   ├── processing/               # HTML cleaner, PII redactor, tiktoken chunker
│   │   ├── llm/                      # OpenAI embeddings & USD cost tracker
│   │   ├── storage/                  # PgVectorStore + local SQLite fallback
│   │   └── sync/                     # CDCPlanner & PipelineRunner
│   ├── bot/                          # SupportBotService & FastAPI server
│   └── dashboard/                    # Streamlit 3-tab UI
├── tests/                            # Pytest suite (CDC, PII, chunker, cost, API)
├── docker-compose.yml                # pgvector + Airflow + FastAPI + Streamlit
├── Dockerfile
└── pyproject.toml
```

---

## Quick Start

### Option 1: Full Stack via Docker Compose (`pgvector` + Apache Airflow + FastAPI + Streamlit)

1. Copy `.env.example` to `.env` and add your `OPENAI_API_KEY`:
   ```bash
   cp .env.example .env
   ```
2. Start all services:
   ```bash
   docker compose up --build -d
   ```
3. Access the services:
   - **Streamlit Dashboard**: http://localhost:8501
   - **FastAPI Docs (Swagger)**: http://localhost:8000/docs
   - **Airflow UI** (`admin` / `admin`): http://localhost:8080

---

### Option 2: Local Python Setup & Tests (No Docker Required)

For local development or quick testing, the project includes a zero-dependency SQLite vector backend (`STORE_BACKEND=sqlite`) and a deterministic mock embedding/chat mode (`EMBEDDING_PROVIDER=mock`, `CHAT_PROVIDER=mock`):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run the automated test suite
pytest -v

# Run the CDC simulation (initial load -> doc update -> doc deletion -> verified zero stale context)
python -m scripts.simulate_cdc_demo
```

To run locally with real **OpenAI** embeddings/chat against SQLite or PostgreSQL:
```bash
# Set OPENAI_API_KEY, STORE_BACKEND, EMBEDDING_PROVIDER=openai, CHAT_PROVIDER=openai in .env
python -m scripts.run_sync
uvicorn src.bot.api:app --reload --port 8000
streamlit run src/dashboard/app.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check & configured storage backend |
| `POST` | `/sync/trigger` | Trigger incremental CDC sync across all or selected sources |
| `POST` | `/ask` | Query the AI Support Bot (searches `active` chunks only, returns citations + cost) |
| `GET` | `/documents` | Inspect `active` and `deleted` document versions & SHA-256 hashes |
| `GET` | `/metrics/sync-runs` | View pipeline sync history (new/updated/unchanged/deleted counts) |
| `GET` | `/metrics/costs` | View aggregated OpenAI token usage, USD spend, and CDC token savings |

---

## Resume Highlights (Sample Bullet Points)

- **Built an automated RAG & AI Feature Store pipeline** using **Python, Apache Airflow, OpenAI Embeddings (`text-embedding-3-small`), and PostgreSQL (`pgvector` with HNSW indexing)** to continuously ingest SaaS documentation, support tickets, and changelogs.
- **Engineered SHA-256 Change Data Capture (CDC)** logic to detect document inserts, updates, and deletions—atomically purging stale vector chunks and skipping unchanged documents to prevent hallucinated/outdated AI support answers while eliminating redundant embedding API calls.
- **Implemented data governance & FinOps observability** including regex-based PII redaction (emails, phone numbers, API tokens), `tiktoken` section-aware chunking, and per-call OpenAI token/USD cost logging surfaced via a **FastAPI** backend and **Streamlit** analytics dashboard.
