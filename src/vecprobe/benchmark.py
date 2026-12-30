"""Shared deterministic IR benchmark runner used by MCP server and CLI."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

from vecprobe.adapters.base import VectorStoreAdapter
from vecprobe.embedders import Embedder
from vecprobe.metrics import (
    hit_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from vecprobe.models import (
    BenchmarkResult,
    BenchmarkSummary,
    DistanceMetric,
    GoldenItem,
    MissReason,
    QueryEvalResult,
)
from vecprobe.store import RunStore


def load_golden_set(path: str | Path) -> list[GoldenItem]:
    """Load golden queries from a JSON or YAML file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {file_path}")
    raw = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(raw)
    else:
        data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("Golden dataset must be a list of query objects.")
    return [GoldenItem.model_validate(item) for item in data]


async def _classify_miss(
    adapter: VectorStoreAdapter,
    table: str,
    id_column: str,
    vector_column: str,
    query_vector: list[float],
    metric: DistanceMetric,
    where_clause: str | None,
    relevant: set[str],
    k: int,
) -> MissReason:
    """Classify why a query failed to retrieve relevant IDs in top-k."""
    exact_ids, _ = await adapter.search_ids(
        table=table,
        id_column=id_column,
        vector_column=vector_column,
        query_vector=query_vector,
        metric=metric,
        where_clause=where_clause,
        k=k,
        exact=True,
    )
    if any(doc_id in relevant for doc_id in exact_ids):
        return "INDEX_RECALL_LOSS"

    deep_k = max(50, k * 5)
    deep_ids, _ = await adapter.search_ids(
        table=table,
        id_column=id_column,
        vector_column=vector_column,
        query_vector=query_vector,
        metric=metric,
        where_clause=where_clause,
        k=deep_k,
        exact=True,
    )
    if any(doc_id in relevant for doc_id in deep_ids):
        return "RANK_DROP"

    if where_clause:
        unfiltered_ids, _ = await adapter.search_ids(
            table=table,
            id_column=id_column,
            vector_column=vector_column,
            query_vector=query_vector,
            metric=metric,
            where_clause=None,
            k=deep_k,
            exact=True,
        )
        if any(doc_id in relevant for doc_id in unfiltered_ids):
            return "FILTER_CROWDING"

    return "INGESTION_GAP"


async def run_benchmark(
    adapter: VectorStoreAdapter,
    embedder: Embedder,
    store: RunStore,
    golden_path: str | Path,
    table: str,
    id_column: str,
    vector_column: str,
    metric: DistanceMetric = "cosine",
    k: int = 5,
    label: str = "default",
) -> BenchmarkResult:
    """Execute a golden evaluation set, classify misses, and persist snapshot to SQLite."""
    items = load_golden_set(golden_path)
    if not items:
        raise ValueError("Golden dataset is empty.")

    # Batch-embed queries that do not supply raw query_vector.
    text_indices = [i for i, item in enumerate(items) if item.query_vector is None]
    embedded_map: dict[int, list[float]] = {}
    if text_indices:
        texts: list[str] = []
        for idx in text_indices:
            q_text = items[idx].query
            if not q_text:
                raise ValueError(f"Golden item {items[idx].id!r} requires either 'query' or 'query_vector'.")
            texts.append(q_text)
        vectors = await embedder.embed(texts)
        if len(vectors) != len(text_indices):
            raise RuntimeError(
                f"Embedder returned {len(vectors)} vectors for {len(text_indices)} queries."
            )
        for idx, vec in zip(text_indices, vectors):
            embedded_map[idx] = vec

    query_results: list[QueryEvalResult] = []
    latencies: list[float] = []
    miss_counts: dict[str, int] = {}

    for i, item in enumerate(items):
        vec = item.query_vector if item.query_vector is not None else embedded_map[i]
        relevant = set(item.expected_ids)
        retrieved, latency_ms = await adapter.search_ids(
            table=table,
            id_column=id_column,
            vector_column=vector_column,
            query_vector=vec,
            metric=metric,
            where_clause=item.filter,
            k=k,
            exact=False,
        )
        latencies.append(latency_ms)

        p_at_k = precision_at_k(retrieved, relevant, k)
        r_at_k = recall_at_k(retrieved, relevant, k)
        h_at_k = hit_at_k(retrieved, relevant, k)
        rr = reciprocal_rank(retrieved[:k], relevant)
        ndcg = ndcg_at_k(retrieved, relevant, k)

        miss_reason: MissReason | None = None
        if h_at_k < 1.0 and relevant:
            miss_reason = await _classify_miss(
                adapter=adapter,
                table=table,
                id_column=id_column,
                vector_column=vector_column,
                query_vector=vec,
                metric=metric,
                where_clause=item.filter,
                relevant=relevant,
                k=k,
            )
            miss_counts[miss_reason] = miss_counts.get(miss_reason, 0) + 1

        query_results.append(
            QueryEvalResult(
                query_id=item.id,
                query=item.query,
                filter=item.filter,
                expected_ids=item.expected_ids,
                retrieved_ids=retrieved,
                precision_at_k=round(p_at_k, 6),
                recall_at_k=round(r_at_k, 6),
                hit_at_k=round(h_at_k, 6),
                reciprocal_rank=round(rr, 6),
                ndcg_at_k=round(ndcg, 6),
                latency_ms=round(latency_ms, 3),
                miss_reason=miss_reason,
            )
        )

    n = len(query_results)
    summary = BenchmarkSummary(
        total_queries=n,
        k=k,
        precision_at_k=round(sum(q.precision_at_k for q in query_results) / n, 6),
        recall_at_k=round(sum(q.recall_at_k for q in query_results) / n, 6),
        hit_at_k=round(sum(q.hit_at_k for q in query_results) / n, 6),
        mrr=round(sum(q.reciprocal_rank for q in query_results) / n, 6),
        ndcg_at_k=round(sum(q.ndcg_at_k for q in query_results) / n, 6),
        p50_latency_ms=round(percentile(latencies, 50), 3),
        p95_latency_ms=round(percentile(latencies, 95), 3),
        miss_counts=miss_counts,
    )

    result = BenchmarkResult(
        run_id=uuid.uuid4().hex[:12],
        label=label,
        created_at=datetime.now(timezone.utc),
        table=table,
        metric=metric,
        k=k,
        summary=summary,
        results=query_results,
    )
    store.save_run(result)
    return result
