"""Live pgvector integration tests. Skipped unless VECPROBE_TEST_DSN is set."""

from __future__ import annotations

import os

import pytest

from vecprobe.adapters.pgvector import PgVectorAdapter
from vecprobe.safety import UnsafeSQLError

DSN = os.getenv("VECPROBE_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="VECPROBE_TEST_DSN not set")


@pytest.fixture
def seeded_table():
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(DSN, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
            cur.execute("DROP TABLE IF EXISTS vecprobe_it_docs")
            cur.execute(
                """
                CREATE TABLE vecprobe_it_docs (
                    id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(4)
                )
                """
            )
            rows = [
                ("d1", "acme", "Annual plans are eligible for a full refund within thirty days.", [1.0, 0.0, 0.0, 0.0]),
                ("d2", "acme", "cut off chunk without punctuation at the end", [0.9, 0.1, 0.0, 0.0]),
                ("d3", "other", "Other tenant document about billing cycles and invoices.", [0.85, 0.15, 0.0, 0.0]),
                ("d4", "acme", "Tiny", [0.0, 0.0, 0.0, 0.0]),  # zero vector
                ("d5", "acme", "Annual plans are eligible for a full refund within thirty days.", None),  # NULL vector
            ]
            cur.executemany(
                "INSERT INTO vecprobe_it_docs (id, tenant_id, content, embedding) VALUES (%s, %s, %s, %s)",
                rows,
            )
            cur.execute(
                "CREATE INDEX vecprobe_it_hnsw ON vecprobe_it_docs USING hnsw (embedding vector_cosine_ops)"
            )
            cur.execute("ANALYZE vecprobe_it_docs")
    yield "vecprobe_it_docs"
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS vecprobe_it_docs")


async def test_pgvector_end_to_end(seeded_table):
    adapter = PgVectorAdapter(DSN, statement_timeout_ms=5000)

    diag = await adapter.diagnose_store(
        table=seeded_table,
        vector_column="embedding",
        content_column="content",
        expected_metric="cosine",
    )
    assert diag.extversion is not None
    assert diag.dimensions == 4
    assert diag.sample_stats.null_vector_count == 1
    assert diag.sample_stats.zero_vector_count == 1
    assert diag.sample_stats.duplicate_content_count == 1

    insp = await adapter.inspect_retrieval(
        table=seeded_table,
        id_column="id",
        vector_column="embedding",
        content_column="content",
        query_vector=[1.0, 0.0, 0.0, 0.0],
        metric="cosine",
        where_clause="tenant_id = 'acme' AND embedding IS NOT NULL",
        k=2,
        near_miss_k=1,
    )
    assert insp.returned == 2
    assert insp.chunks[0].id == "d1"
    assert "<untrusted_chunk_data>" in insp.chunks[0].content

    expl = await adapter.explain_vector_query(
        f"SELECT id FROM {seeded_table} WHERE embedding IS NOT NULL ORDER BY embedding <=> '[1,0,0,0]'::vector LIMIT 3"
    )
    assert expl.execution_time_ms is not None
    assert expl.scan_types

    audit = await adapter.audit_ann_recall(
        table=seeded_table,
        id_column="id",
        vector_column="embedding",
        query_vector=[1.0, 0.0, 0.0, 0.0],
        metric="cosine",
        where_clause="tenant_id = 'acme' AND embedding IS NOT NULL",
        k=2,
    )
    assert 0.0 <= audit.recall_at_k <= 1.0

    # Defense-in-depth: write query rejected before hitting Postgres
    with pytest.raises(UnsafeSQLError):
        await adapter.explain_vector_query(f"DELETE FROM {seeded_table}")
