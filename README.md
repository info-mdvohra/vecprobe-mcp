# `vecprobe-mcp`

> *Other vector MCPs give your AI agent memory. `vecprobe-mcp` gives your coding agent an X-ray into your existing vector store—catching silent index bugs, exposing bad chunks, and proving every retrieval fix with real `Recall@k` and `MRR` diffs.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![MCP SDK v2](https://img.shields.io/badge/MCP-SDK%20v2%20(2026--07--28)-green.svg)](https://modelcontextprotocol.io/)

**`vecprobe-mcp`** is a **zero-instrumentation, strictly read-only** Model Context Protocol (MCP) server built on **MCP Python SDK v2 (`MCPServer`)** and aligned with the stateless **`2026-07-28`** MCP specification.

Most vector-DB MCPs treat **RAG as a tool** (letting agents upsert/search documents as memory). `vecprobe-mcp` flips that model to **RAG as the system under test**—giving coding agents (Cursor, Claude Code, Antigravity) direct diagnostic visibility into:
1. **Silent DB / ANN Bugs:** Missing HNSW/IVFFlat indexes, operator-class mismatches, unindexable dimensions, corrupted/NULL/zero/NaN vectors, and filtered-query recall collapse.
2. **Opaque Retrieval & Chunking Failures:** Returned chunks, distance scores, flat similarity curves, near-miss candidates, and chunk-boundary anomalies.
3. **Deterministic IR Regression Testing:** Pure-Python `Precision@k`, `Recall@k`, `Hit@k`, `MRR`, and `nDCG@k` against a local golden set with SQLite run diffs—no LLM-as-a-judge cost.

- **v0.1:** `pgvector` core (version-aware for `pgvector 1.0.0` and `0.8.x`)
- **v0.2 (planned):** `Qdrant` and `Chroma` adapters behind the same `VectorStoreAdapter` protocol

---

## Architecture

![vecprobe-mcp v0.1 Architecture](docs/Architecture.webp)

*(Editable source: [docs/architecture.drawio](docs/architecture.drawio))*

### How It Works
`vecprobe-mcp` is organized into three clean, decoupled layers:
1. **Clients & Execution Surfaces:** Coding agents connect over `stdio` (`uvx`), remote/VPC teams connect over stateless Streamable HTTP (`Origin` allowlist + Bearer auth), and CI pipelines run the same engine via `vecprobe bench` against local JSON/YAML golden sets and `.vecprobe/runs.db`.
2. **Stateless MCP Server, Safety & Pure-Python Engine:** Built on **MCP Python SDK v2 (`MCPServer`, `2026-07-28` spec)**, every call passes through `safety.py` (`sqlglot` AST validation, `<untrusted_chunk_data>` framing, `max_chars` budget, opt-in PII masking) before reaching pure-Python diagnostic rules (`pgvector_rules.py`, `heuristics.py`, `metrics.py`).
3. **Pluggable Adapter Layer:** All database I/O sits behind `VectorStoreAdapter` (`adapters/base.py`). v0.1 implements `PgVectorAdapter` using `psycopg3` with `default_transaction_read_only = on` and transaction-local `statement_timeout`, keeping v0.2 (`Qdrant`, `Chroma`) drop-in ready.

### Why This Architecture Is Effective
- **Zero lock-in & zero heavy dependencies:** Core evaluation, heuristics, and `pgvector` rule checks are pure Python (no PyTorch), so `uvx` startup is fast and unit tests run in milliseconds without a database.
- **Safe on staging & read-replicas:** Defense-in-depth combines least-privileged DB roles, `sqlglot` AST blocking, transaction-local timeouts, and prompt-injection XML boundaries.
- **One engine for interactive debugging + CI:** Coding agents and GitHub Actions merge gates share the exact same IR metrics (`Precision@k`, `Recall@k`, `Hit@k`, `MRR`, `nDCG@k`) and SQLite diff history.

---

## Benchmarks & Visual Proof

![vecprobe-mcp Benchmarks & Recall Proof](docs/benchmark.svg)

---

## Quickstart (`stdio` via `uvx`)

Add this to Cursor, Claude Code, Claude Desktop, or Antigravity:

```json
{
  "mcpServers": {
    "vecprobe": {
      "command": "uvx",
      "args": ["vecprobe-mcp[pgvector]"],
      "env": {
        "VECPROBE_DSN": "postgresql://readonly:pass@localhost:5432/rag_db",
        "VECPROBE_EMBEDDING_PROVIDER": "ollama",
        "VECPROBE_EMBEDDING_MODEL": "nomic-embed-text"
      }
    }
  }
}
```

### Supported Embedding Providers
- `none` *(default)*: pass raw `query_vector` directly (zero external API keys required).
- `ollama`: local or remote Ollama (`/api/embed`, with automatic fallback to `/api/embeddings`).
- `openai`: OpenAI or any OpenAI-compatible `/embeddings` HTTP endpoint.

---

## Connecting PostgreSQL (`VECPROBE_DSN`)

### 1. Create a Read-Only PostgreSQL Role *(Recommended)*
```sql
CREATE USER vecprobe_ro WITH PASSWORD 'strong-password';
GRANT CONNECT ON DATABASE rag_db TO vecprobe_ro;
GRANT USAGE ON SCHEMA public TO vecprobe_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO vecprobe_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO vecprobe_ro;
```

### 2. Connection String Formats
- **Local / Docker Postgres:**
  `postgresql://vecprobe_ro:pass@127.0.0.1:5432/rag_db`
- **Managed Postgres (Neon / Supabase / RDS / Cloud SQL with SSL):**
  `postgresql://vecprobe_ro:pass@your-host.neon.tech:5432/rag_db?sslmode=require`

> **Tip:** If your password contains special characters (`@`, `#`, `/`, `:`), URL-encode them (e.g., `@` → `%40`). `vecprobe-mcp` requires no schema changes or extra extensions beyond `pgvector`.

---

## The 6 Read-Only MCP Tools

All 6 tools are annotated `read_only_hint=True` and enforce read-only execution at both the SQL AST and PostgreSQL transaction layers.

| Tool | What It Diagnoses |
| :--- | :--- |
| **`diagnose_store`** | Reads `extversion` (`pgvector 1.0.0` vs `0.8.x`, flagging `<0.8.7` / `CVE-2026-103484` and `<0.8.3` HNSW vacuum advisories), checks HNSW/IVFFlat indexes, opclass alignment (`<->`, `<=>`, `<#>`), dimension limits (`vector` 2,000 / `halfvec` 4,000 / `bit` 64,000 / `sparsevec` 1,000), and runs `TABLESAMPLE` scans for `NULL`, all-zero, `NaN`/`Inf` vectors, and duplicate content hashes. |
| **`inspect_retrieval`** | Fetches top-`k` plus optional near-miss chunks, computes score-spread diagnostics (flags flat similarity curves), and runs pure-Python chunk-health heuristics (`mid_sentence_start`, `mid_sentence_end`, `too_short`, `orphaned_markdown_table`, `duplicate_text`). |
| **`explain_vector_query`** | Validates SQL as strictly read-only via `sqlglot` AST parsing, runs `EXPLAIN (ANALYZE, BUFFERS[, SETTINGS], FORMAT JSON)`, and surfaces `Seq Scan` fallbacks, `Rows Removed by Filter`, shared buffer hits/reads, and planner GUCs. |
| **`audit_ann_recall`** *(flagship)* | Runs your parameterized query (with its real `WHERE` filter) once with the ANN index enabled and once with `SET LOCAL enable_indexscan = off` inside one read-only transaction. Reports exact `Recall@k`, row shortfall (`got < LIMIT`), latency delta, and transaction-safe **`SET LOCAL`** fix recommendations (`relaxed_order` vs `strict_order`, `ef_search`, partial HNSW index, or B-tree/exact scan). |
| **`benchmark_retrieval`** | Evaluates a local JSON/YAML golden dataset using pure-Python `Precision@k`, `Recall@k`, `Hit@k`, `MRR`, `nDCG@k`, and `p50`/`p95` latency. Classifies every miss into `INDEX_RECALL_LOSS`, `RANK_DROP`, `FILTER_CROWDING`, or `INGESTION_GAP`. Saves snapshots to `.vecprobe/runs.db`. |
| **`diff_benchmarks`** | Compares two saved SQLite snapshots (baseline vs candidate) with metric deltas and per-query regressions/improvements. |

---

## Agent Debugging Playbook

See [SKILL.md](SKILL.md) for the 4-step coding-agent loop:
1. **`diagnose_store`** — verify index, opclass, `pgvector` version, and embedding health.
2. **`inspect_retrieval` / `explain_vector_query` / `audit_ann_recall`** — pinpoint whether the failure is DB/index, filter selectivity, or chunking.
3. **Edit pipeline** — apply the smallest targeted fix (using `SET LOCAL`, never session-level `SET` on pooled connections).
4. **`benchmark_retrieval` + `diff_benchmarks`** — prove the fix improved `MRR` and `Recall@k` without regressing other queries.

---

## CI Merge Gate Mode (GitHub Actions)

Run the exact same deterministic benchmark engine from the command line:

```bash
vecprobe bench \
  --golden evals/golden.json \
  --table rag_chunks \
  --id-col id \
  --vector-col embedding \
  --metric cosine \
  --k 5 \
  --label pr-check \
  --fail-under-mrr 0.80 \
  --fail-under-recall 0.85
```

Exits with code `1` if thresholds fail. Compare any two saved runs with:

```bash
vecprobe diff --baseline <run_id_1> --candidate <run_id_2>
```

---

## Defense-in-Depth Read-Only Safety

1. **Least-privileged DB role:** Always connect with a read-only PostgreSQL role (`SELECT` only) as your primary guardrail.
2. **Transaction-level locks:** Every connection sets `default_transaction_read_only = on` and transaction-local `statement_timeout` via `set_config('statement_timeout', ..., true)` (default `5000 ms`).
3. **SQL AST validation:** Every user-supplied SQL query and `where_clause` is parsed by `sqlglot` to block DML/DDL, multi-statement injection, and dangerous functions (`pg_sleep`, `pg_read_file`, `dblink`, etc.).
4. **Context protection:** Responses are capped by `max_chars` (default `20,000`) with truncation metadata.
5. **Prompt-injection & PII defense:** Returned chunk text is wrapped inside `<untrusted_chunk_data>...</untrusted_chunk_data>` tags, with opt-in PII masking (`VECPROBE_MASK_PII=true`) for emails, phone numbers, and API keys.
6. **Stdio framing safety:** All logs go strictly to `stderr` on `stdio` (never `stdout`).

---

## Self-Hosted Streamable HTTP (VPC / Team Deployment)

Deploy next to a staging read-replica using the included [Dockerfile](Dockerfile):

```bash
docker build -t vecprobe-mcp .
docker run -d -p 8080:8080 \
  -e VECPROBE_DSN="postgresql://readonly:pass@db:5432/rag_db" \
  -e VECPROBE_API_TOKEN="your-secret-bearer-token" \
  -e VECPROBE_ALLOWED_ORIGINS="https://your-client-origin" \
  vecprobe-mcp
```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VECPROBE_DSN` | *(required for DB tools)* | PostgreSQL connection string |
| `VECPROBE_STATEMENT_TIMEOUT_MS` | `5000` | Per-statement timeout in milliseconds |
| `VECPROBE_EMBEDDING_PROVIDER` | `none` | `none`, `ollama`, or `openai` |
| `VECPROBE_EMBEDDING_MODEL` | — | Embedding model name |
| `VECPROBE_EMBEDDING_API_KEY` | — | Optional API key for OpenAI-compatible provider |
| `VECPROBE_EMBEDDING_BASE_URL` | provider default | Custom HTTP endpoint URL |
| `VECPROBE_DB_PATH` | `.vecprobe/runs.db` | Local SQLite benchmark history path |
| `VECPROBE_MAX_CHARS` | `20000` | Per-tool character budget |
| `VECPROBE_MASK_PII` | `false` | Mask emails, phone numbers, and API keys |
| `VECPROBE_API_TOKEN` | — | Optional Bearer token for HTTP transport |
| `VECPROBE_ALLOWED_ORIGINS` | — | Comma-separated `Origin` allowlist for HTTP transport |

---

## How `vecprobe-mcp` Compares to Existing MCPs

| MCP / Tool | Primary Job | Gap `vecprobe-mcp` Fills |
| :--- | :--- | :--- |
| **Postgres MCP Pro** (`crystaldba/postgres-mcp`) | General PostgreSQL DBA (`EXPLAIN`, `hypopg`, `pg_stat_statements`) | Relational SQL only — no `pgvector` `1.0.0`/`0.8.x` rules, `audit_ann_recall`, chunk flags, or IR evals |
| **`vecscope-mcp`** (`076923/vecscope`) | Embedding geometry & recall sweeps (`.npy`, `.parquet`, stores) | No live Postgres `EXPLAIN`, `pgvector` CVE/opclass checks, chunk-boundary heuristics, or `sqlglot` guard |
| **`rag-eval-mcp`** (`sahariya-divyansh/rag-eval-mcp`) | Local RAG hit-rate & MRR evaluation | No live vector-DB probing, miss triage (`INDEX_RECALL_LOSS` / `FILTER_CROWDING`), or SQLite diffs |
| **Qdrant / Chroma / `pgvector` Memory MCPs** | Agent memory & CRUD (`qdrant-store`/`find`, `chroma-mcp`) | Built to *use* RAG as memory, not to audit or regression-test an existing RAG pipeline |
| **LangSmith Remote MCP / `debug-doctor-mcp`** | LLM app trace observability / static playbook Q&A | Trace-level or static Q&A — does not inspect live vector indexes or run ANN vs exact recall checks |

---

## Local Development & Testing

```bash
pip install -e ".[pgvector,dev]"
pytest tests/ -k "not pgvector_int" -v
```

Run the live `pgvector` integration suite against a local Docker container:

```bash
docker run -d --name vecprobe-pg -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=vecprobe_test -p 5433:5432 pgvector/pgvector:pg16
VECPROBE_TEST_DSN="postgresql://postgres:postgres@127.0.0.1:5433/vecprobe_test" pytest tests/test_pgvector_int.py -v
docker rm -f vecprobe-pg
```

---

## Author

**Mohammad Vohra** — AI Engineer

Building practical developer tooling, reliable RAG systems, and production MCP infrastructure.

- GitHub: [@info-mdvohra](https://github.com/info-mdvohra)

---

## License

MIT
