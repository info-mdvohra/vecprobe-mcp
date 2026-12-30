"""Abstract VectorStoreAdapter protocol for v0.1 (pgvector) and v0.2 (Qdrant, Chroma)."""

from __future__ import annotations

from typing import Any, Protocol

from vecprobe.models import (
    AuditAnnRecallResult,
    DiagnoseStoreResult,
    DistanceMetric,
    ExplainQueryResult,
    InspectRetrievalResult,
)


class VectorStoreAdapter(Protocol):
    """Read-only diagnostic interface implemented by each vector store backend."""

    async def diagnose_store(
        self,
        table: str,
        vector_column: str,
        content_column: str | None = None,
        sample_size: int = 1000,
        expected_metric: DistanceMetric | None = None,
    ) -> DiagnoseStoreResult: ...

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
    ) -> InspectRetrievalResult: ...

    async def explain_vector_query(
        self,
        sql: str,
        params: list[Any] | None = None,
    ) -> ExplainQueryResult: ...

    async def audit_ann_recall(
        self,
        table: str,
        id_column: str,
        vector_column: str,
        query_vector: list[float],
        metric: DistanceMetric = "cosine",
        where_clause: str | None = None,
        k: int = 10,
    ) -> AuditAnnRecallResult: ...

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
    ) -> tuple[list[str], float]: ...

    async def close(self) -> None: ...
