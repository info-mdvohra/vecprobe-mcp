"""In-memory MCP SDK v2 Client tests across all 6 read-only tools."""

from __future__ import annotations

import json
from typing import Any

from vecprobe.config import VecProbeConfig
from vecprobe.models import (
    AuditAnnRecallResult,
    DiagnoseStoreResult,
    DistanceMetric,
    ExplainQueryResult,
    Finding,
    InspectRetrievalResult,
    SampleStats,
)
from vecprobe.server import create_server
from vecprobe.store import RunStore


class FakeAdapter:
    async def diagnose_store(
        self,
        table: str,
        vector_column: str,
        content_column: str | None = None,
        sample_size: int = 1000,
        expected_metric: DistanceMetric | None = None,
    ) -> DiagnoseStoreResult:
        return DiagnoseStoreResult(
            extversion="1.0.0",
            postgres_version="16.4",
            postgres_version_num=160004,
            table=table,
            vector_column=vector_column,
            vector_type="vector(3)",
            dimensions=3,
            sample_stats=SampleStats(sampled_rows=10, estimated_total_rows=10),
            findings=[Finding(code="pgvector_1_strict_order_default", severity="ok", message="OK")],
        )

    async def inspect_retrieval(
        self,
        table: str,
        id_column: str,
        vector_column: str,
        content_column: str,
        query_vector: list[float],
        metric: DistanceMetric = "cosine",
        metadata_columns: list[str] | None = None,
        where_clause: str | None = None,
        k: int = 10,
        near_miss_k: int = 0,
        max_chars: int = 20_000,
        mask_pii_enabled: bool = False,
    ) -> InspectRetrievalResult:
        return InspectRetrievalResult(metric=metric, k=k, returned=0)

    async def explain_vector_query(
        self,
        sql: str,
        params: list[Any] | None = None,
    ) -> ExplainQueryResult:
        return ExplainQueryResult(
            execution_time_ms=1.2,
            scan_types=["Index Scan"],
            index_names=["docs_hnsw_idx"],
        )

    async def audit_ann_recall(
        self,
        table: str,
        id_column: str,
        vector_column: str,
        query_vector: list[float],
        metric: DistanceMetric = "cosine",
        where_clause: str | None = None,
        k: int = 10,
    ) -> AuditAnnRecallResult:
        return AuditAnnRecallResult(
            metric=metric,
            k=k,
            where_clause=where_clause,
            ann_returned=1,
            exact_returned=2,
            shortfall=1,
            recall_at_k=0.5,
            ann_latency_ms=3.0,
            exact_latency_ms=2.0,
            latency_delta_ms=1.0,
            ann_ids=["d1"],
            exact_ids=["d1", "d2"],
            missed_ids=["d2"],
        )

    async def search_ids(
        self,
        table: str,
        id_column: str,
        vector_column: str,
        query_vector: list[float],
        metric: DistanceMetric = "cosine",
        where_clause: str | None = None,
        k: int = 10,
        exact: bool = False,
    ) -> tuple[list[str], float]:
        if where_clause and not exact:
            return ["d1"], 2.0
        return ["d1", "d2", "d3"][:k], 3.0

    async def close(self) -> None:
        return None


async def test_all_six_tools_via_mcp_server(tmp_path):
    golden_path = tmp_path / "golden.json"
    golden_path.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "query_vector": [1.0, 0.0, 0.0],
                    "expected_ids": ["d2"],
                    "filter": "tenant_id = 'acme'",
                },
                {
                    "id": "q2",
                    "query_vector": [0.0, 1.0, 0.0],
                    "expected_ids": ["d1"],
                },
            ]
        ),
        encoding="utf-8",
    )

    cfg = VecProbeConfig(db_path=str(tmp_path / "runs.db"))
    store = RunStore(cfg.db_path)
    mcp = create_server(config=cfg, adapter=FakeAdapter(), store=store)

    try:
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "diagnose_store",
            "inspect_retrieval",
            "explain_vector_query",
            "audit_ann_recall",
            "benchmark_retrieval",
            "diff_benchmarks",
        }
        assert all(t.annotations is not None and t.annotations.read_only_hint is True for t in tools)

        # Call each tool directly via MCPServer.call_tool (in-memory)
        def _parse(res):
            # MCP SDK v2 call_tool returns (content, structured) or CallToolResult
            if isinstance(res, dict):
                return res
            if isinstance(res, tuple) and len(res) >= 2 and isinstance(res[1], dict):
                return res[1]
            content = getattr(res, "content", res)
            if isinstance(content, list) and content:
                return json.loads(content[0].text)
            raise AssertionError(f"Unexpected tool response: {res!r}")

        diag = _parse(await mcp.call_tool("diagnose_store", {"table": "docs", "vector_column": "emb"}))
        assert diag["extversion"] == "1.0.0"

        insp = _parse(
            await mcp.call_tool(
                "inspect_retrieval",
                {
                    "table": "docs",
                    "id_column": "id",
                    "vector_column": "emb",
                    "content_column": "content",
                    "query_vector": [1.0, 0.0, 0.0],
                },
            )
        )
        assert insp["metric"] == "cosine"

        expl = _parse(await mcp.call_tool("explain_vector_query", {"sql": "SELECT 1"}))
        assert expl["scan_types"] == ["Index Scan"]

        audit = _parse(
            await mcp.call_tool(
                "audit_ann_recall",
                {
                    "table": "docs",
                    "id_column": "id",
                    "vector_column": "emb",
                    "query_vector": [1.0, 0.0, 0.0],
                    "where_clause": "tenant_id = 'acme'",
                },
            )
        )
        assert audit["recall_at_k"] == 0.5
        assert audit["shortfall"] == 1

        bench1 = _parse(
            await mcp.call_tool(
                "benchmark_retrieval",
                {
                    "golden_path": str(golden_path),
                    "table": "docs",
                    "id_column": "id",
                    "vector_column": "emb",
                    "k": 2,
                    "label": "baseline",
                },
            )
        )
        assert bench1["summary"]["miss_counts"].get("INDEX_RECALL_LOSS") == 1

        bench2 = _parse(
            await mcp.call_tool(
                "benchmark_retrieval",
                {
                    "golden_path": str(golden_path),
                    "table": "docs",
                    "id_column": "id",
                    "vector_column": "emb",
                    "k": 2,
                    "label": "candidate",
                },
            )
        )

        diff = _parse(
            await mcp.call_tool(
                "diff_benchmarks",
                {
                    "baseline_run_id": bench1["run_id"],
                    "candidate_run_id": bench2["run_id"],
                },
            )
        )
        assert diff["metric_deltas"]["mrr"] == 0.0
    finally:
        store.close()
