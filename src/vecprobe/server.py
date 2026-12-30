"""vecprobe-mcp server built on MCP Python SDK v2 (MCPServer).

Aligned with the stateless 2026-07-28 MCP spec:
- Never relies on initialize session state or Mcp-Session-Id.
- Logs strictly to stderr in stdio mode (never stdout).
- Supports Streamable HTTP with Origin validation and optional Bearer token auth.
- Uses standard JSON-RPC invalid-params semantics (-32602).
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from vecprobe.adapters.base import VectorStoreAdapter
from vecprobe.adapters.pgvector import PgVectorAdapter
from vecprobe.benchmark import run_benchmark
from vecprobe.config import VecProbeConfig
from vecprobe.embedders import Embedder, build_embedder
from vecprobe.models import DistanceMetric
from vecprobe.safety import enforce_char_budget
from vecprobe.store import RunStore

logger = logging.getLogger("vecprobe")


def configure_logging(transport: str = "stdio") -> None:
    """Route all logs strictly to stderr on stdio to protect JSON-RPC framing."""
    handler = logging.StreamHandler(sys.stderr)
    if transport == "http":
        formatter = logging.Formatter(
            '{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}'
        )
    else:
        formatter = logging.Formatter("[vecprobe] %(levelname)s %(message)s")
    handler.setFormatter(formatter)
    root = logging.getLogger("vecprobe")
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


async def _resolve_query_vector(
    embedder: Embedder,
    query_text: str | None,
    query_vector: list[float] | None,
) -> list[float]:
    if query_vector is not None:
        return [float(x) for x in query_vector]
    if query_text:
        vecs = await embedder.embed([query_text])
        return vecs[0]
    raise ValueError("Provide either 'query_vector' or 'query_text'.")


def _build_default_adapter(config: VecProbeConfig) -> VectorStoreAdapter:
    if not config.dsn:
        raise ValueError(
            "VECPROBE_DSN is not set. Provide a read-only PostgreSQL connection string."
        )
    return PgVectorAdapter(dsn=config.dsn, statement_timeout_ms=config.statement_timeout_ms)


def create_server(
    config: VecProbeConfig | None = None,
    adapter: VectorStoreAdapter | None = None,
    embedder: Embedder | None = None,
    store: RunStore | None = None,
) -> MCPServer:
    """Create and configure the 6-tool read-only VecProbe MCPServer."""
    cfg = config or VecProbeConfig.from_env()
    emb = embedder or build_embedder(cfg)
    run_store = store or RunStore(cfg.db_path)

    def _get_adapter() -> VectorStoreAdapter:
        nonlocal adapter
        if adapter is None:
            adapter = _build_default_adapter(cfg)
        return adapter

    mcp = MCPServer("vecprobe-mcp")
    ro_annotations = ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )

    @mcp.tool(annotations=ro_annotations)
    async def diagnose_store(
        table: str,
        vector_column: str,
        content_column: str | None = None,
        sample_size: int = 1000,
        expected_metric: DistanceMetric | None = None,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Inspect pgvector version, CVEs, indexes, opclasses, dim limits, and sampled bad vectors."""
        result = await _get_adapter().diagnose_store(
            table=table,
            vector_column=vector_column,
            content_column=content_column,
            sample_size=sample_size,
            expected_metric=expected_metric,
        )
        return enforce_char_budget(result.model_dump(mode="json"), max_chars or cfg.max_chars)

    @mcp.tool(annotations=ro_annotations)
    async def inspect_retrieval(
        table: str,
        id_column: str,
        vector_column: str,
        content_column: str,
        query_text: str | None = None,
        query_vector: list[float] | None = None,
        metric: DistanceMetric = "cosine",
        metadata_columns: list[str] | None = None,
        where_clause: str | None = None,
        k: int = 10,
        near_miss_k: int = 0,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Fetch top-k (and optional near-miss) chunks with score spread and chunk-health flags."""
        vec = await _resolve_query_vector(emb, query_text, query_vector)
        budget = max_chars or cfg.max_chars
        result = await _get_adapter().inspect_retrieval(
            table=table,
            id_column=id_column,
            vector_column=vector_column,
            content_column=content_column,
            query_vector=vec,
            metric=metric,
            metadata_columns=metadata_columns,
            where_clause=where_clause,
            k=k,
            near_miss_k=near_miss_k,
            max_chars=budget,
            mask_pii_enabled=cfg.mask_pii,
        )
        return enforce_char_budget(result.model_dump(mode="json"), budget)

    @mcp.tool(annotations=ro_annotations)
    async def explain_vector_query(
        sql: str,
        params: list[Any] | None = None,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Validate SQL as strictly read-only and run EXPLAIN (ANALYZE, BUFFERS[, SETTINGS])."""
        result = await _get_adapter().explain_vector_query(sql=sql, params=params)
        return enforce_char_budget(result.model_dump(mode="json"), max_chars or cfg.max_chars)

    @mcp.tool(annotations=ro_annotations)
    async def audit_ann_recall(
        table: str,
        id_column: str,
        vector_column: str,
        query_text: str | None = None,
        query_vector: list[float] | None = None,
        metric: DistanceMetric = "cosine",
        where_clause: str | None = None,
        k: int = 10,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Compare ANN index scan vs exact brute-force scan inside one read-only transaction."""
        vec = await _resolve_query_vector(emb, query_text, query_vector)
        result = await _get_adapter().audit_ann_recall(
            table=table,
            id_column=id_column,
            vector_column=vector_column,
            query_vector=vec,
            metric=metric,
            where_clause=where_clause,
            k=k,
        )
        return enforce_char_budget(result.model_dump(mode="json"), max_chars or cfg.max_chars)

    @mcp.tool(annotations=ro_annotations)
    async def benchmark_retrieval(
        golden_path: str,
        table: str,
        id_column: str,
        vector_column: str,
        metric: DistanceMetric = "cosine",
        k: int = 5,
        label: str = "default",
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Run a JSON/YAML golden set, compute pure-Python IR metrics, classify misses, save to SQLite."""
        result = await run_benchmark(
            adapter=_get_adapter(),
            embedder=emb,
            store=run_store,
            golden_path=golden_path,
            table=table,
            id_column=id_column,
            vector_column=vector_column,
            metric=metric,
            k=k,
            label=label,
        )
        return enforce_char_budget(result.model_dump(mode="json"), max_chars or cfg.max_chars)

    @mcp.tool(annotations=ro_annotations)
    async def diff_benchmarks(
        baseline_run_id: str,
        candidate_run_id: str,
        max_chars: int | None = None,
    ) -> dict[str, Any]:
        """Compare two saved benchmark snapshots with metric deltas and per-query regressions."""
        diff = run_store.diff_runs(baseline_run_id, candidate_run_id)
        return enforce_char_budget(diff.model_dump(mode="json"), max_chars or cfg.max_chars)

    return mcp


def build_http_app(mcp: MCPServer, config: VecProbeConfig):
    """Wrap MCPServer Streamable HTTP app with Origin check and optional Bearer auth."""
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse

    app = mcp.streamable_http_app()

    class SecurityMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            # Origin validation (DNS-rebinding protection for HTTP transport)
            origin = request.headers.get("origin")
            if origin and config.allowed_origins and origin not in config.allowed_origins:
                return JSONResponse(
                    {"error": f"Origin not allowed: {origin}"},
                    status_code=403,
                )
            # Optional Bearer auth for VPC / self-hosted deployments
            if config.api_token:
                auth = request.headers.get("authorization", "")
                if auth != f"Bearer {config.api_token}":
                    return JSONResponse(
                        {"error": "Unauthorized"},
                        status_code=401,
                    )
            return await call_next(request)

    app.add_middleware(SecurityMiddleware)
    return app


def run_server(
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8080,
) -> None:
    """Start the VecProbe MCP server in stdio or stateless Streamable HTTP mode."""
    configure_logging(transport)
    config = VecProbeConfig.from_env()
    mcp = create_server(config=config)

    if transport == "stdio":
        logger.info("Starting vecprobe-mcp on stdio")
        mcp.run(transport="stdio")
    elif transport == "http":
        import uvicorn

        logger.info("Starting vecprobe-mcp on Streamable HTTP %s:%s", host, port)
        app = build_http_app(mcp, config)
        uvicorn.run(app, host=host, port=port, log_level="info")
    else:
        raise ValueError(f"Unsupported transport: {transport!r}. Use 'stdio' or 'http'.")
