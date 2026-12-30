"""Read-only pgvector adapter built on psycopg v3 and pgvector>=0.5.1."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from vecprobe.heuristics import (
    analyze_chunk_health,
    analyze_score_spread,
    distance_to_score,
)
from vecprobe.models import (
    AuditAnnRecallResult,
    ChunkItem,
    DiagnoseStoreResult,
    DistanceMetric,
    ExplainQueryResult,
    Finding,
    IndexInfo,
    InspectRetrievalResult,
    SampleStats,
)
from vecprobe.pgvector_rules import (
    METRIC_TO_OPERATOR,
    analyze_explain_plan,
    build_recall_recommendations,
    check_dimension_limits,
    check_indexes_and_ops,
    check_pgvector_version,
    parse_index_opclass,
    parse_index_options,
    parse_semver,
)
from vecprobe.safety import (
    mask_pii,
    quote_identifier,
    validate_readonly_sql,
    validate_where_clause,
    wrap_untrusted_chunk,
)


def _split_table_name(table: str) -> tuple[str, str]:
    parts = table.strip().split(".")
    if len(parts) == 2:
        return parts[0], parts[1]
    return "public", parts[0]


def _format_vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.8g}" for v in vec) + "]"


class PgVectorAdapter:
    """Strictly read-only diagnostic adapter for PostgreSQL + pgvector."""

    def __init__(self, dsn: str, statement_timeout_ms: int = 5000) -> None:
        self.dsn = dsn
        self.statement_timeout_ms = statement_timeout_ms

    def _connect(self):
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise RuntimeError(
                "pgvector dependencies are not installed. Install with: "
                "pip install 'vecprobe-mcp[pgvector]'"
            ) from exc

        conn = psycopg.connect(self.dsn, autocommit=False)
        try:
            register_vector(conn)
        except Exception:
            # Connection still works for vector text literals if extension isn't registered on default schema.
            pass
        with conn.cursor() as cur:
            cur.execute("SET default_transaction_read_only = on")
            cur.execute(
                "SELECT set_config('statement_timeout', %s, true)",
                (str(int(self.statement_timeout_ms)),),
            )
        return conn

    def _prepare_readonly_tx(self, cur) -> None:
        cur.execute(
            "SELECT set_config('statement_timeout', %s, true)",
            (str(int(self.statement_timeout_ms)),),
        )

    def _read_settings(self, cur) -> dict[str, str]:
        cur.execute(
            """
            SELECT name, setting
            FROM pg_settings
            WHERE name IN (
                'hnsw.ef_search',
                'hnsw.iterative_scan',
                'hnsw.max_scan_tuples',
                'hnsw.scan_mem_multiplier',
                'ivfflat.probes',
                'work_mem',
                'enable_indexscan'
            )
            """
        )
        return {str(row[0]): str(row[1]) for row in cur.fetchall()}

    def _diagnose_store_sync(
        self,
        table: str,
        vector_column: str,
        content_column: str | None,
        sample_size: int,
        expected_metric: DistanceMetric | None,
    ) -> DiagnoseStoreResult:
        schema_name, table_name = _split_table_name(table)
        q_table = quote_identifier(table, allow_schema=True)
        q_vec = quote_identifier(vector_column)
        q_content = quote_identifier(content_column) if content_column else None

        with self._connect() as conn, conn.cursor() as cur:
            self._prepare_readonly_tx(cur)
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ext_row = cur.fetchone()
            extversion = str(ext_row[0]) if ext_row else None

            cur.execute("SHOW server_version")
            pg_ver = str(cur.fetchone()[0])
            cur.execute("SHOW server_version_num")
            pg_ver_num = int(cur.fetchone()[0])

            settings = self._read_settings(cur)

            # Column type & declared dimension
            cur.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod) AS col_type
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s AND c.relname = %s AND a.attname = %s
                  AND a.attnum > 0 AND NOT a.attisdropped
                """,
                (schema_name, table_name, vector_column),
            )
            col_row = cur.fetchone()
            if col_row is None:
                raise ValueError(f"Column {vector_column!r} not found on table {table!r}.")
            col_type = str(col_row[0])
            dims: int | None = None
            if "(" in col_type and ")" in col_type:
                dim_part = col_type.split("(", 1)[1].split(")", 1)[0]
                if dim_part.isdigit():
                    dims = int(dim_part)

            # Estimated total row count from pg_class
            cur.execute(
                """
                SELECT GREATEST(c.reltuples::bigint, 0)
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s AND c.relname = %s
                """,
                (schema_name, table_name),
            )
            est_row = cur.fetchone()
            est_total = int(est_row[0]) if est_row else 0

            # Indexes on target table mentioning vector_column
            cur.execute(
                """
                SELECT i.relname, am.amname, pg_get_indexdef(i.oid), pg_relation_size(i.oid)
                FROM pg_index ix
                JOIN pg_class t ON t.oid = ix.indrelid
                JOIN pg_namespace n ON n.oid = t.relnamespace
                JOIN pg_class i ON i.oid = ix.indexrelid
                JOIN pg_am am ON am.oid = i.relam
                WHERE n.nspname = %s AND t.relname = %s
                """,
                (schema_name, table_name),
            )
            indexes: list[IndexInfo] = []
            for idx_name, am_name, idx_def, idx_size in cur.fetchall():
                if vector_column.lower() in idx_def.lower():
                    indexes.append(
                        IndexInfo(
                            name=str(idx_name),
                            method=str(am_name),
                            opclass=parse_index_opclass(str(idx_def)),
                            definition=str(idx_def),
                            is_partial=" WHERE " in str(idx_def).upper(),
                            options=parse_index_options(str(idx_def)),
                            size_bytes=int(idx_size) if idx_size is not None else None,
                        )
                    )

            # Sampled data-quality checks
            sample_pct = 100.0
            if est_total > sample_size and est_total > 0:
                sample_pct = max(0.1, min(100.0, (sample_size * 100.0) / est_total))
            from_clause = (
                f"{q_table} TABLESAMPLE SYSTEM ({sample_pct:.2f})"
                if sample_pct < 100.0
                else q_table
            )

            base_type = col_type.lower().split("(")[0].strip()
            is_vector_or_half = base_type in {"vector", "halfvec"}
            zero_expr = (
                f"CASE WHEN {q_vec} IS NOT NULL AND vector_norm({q_vec}) = 0 THEN 1 ELSE 0 END"
                if is_vector_or_half
                else "0"
            )
            nan_expr = (
                f"CASE WHEN {q_vec} IS NOT NULL AND ({q_vec}::text ~* '(nan|inf)') THEN 1 ELSE 0 END"
                if is_vector_or_half
                else "0"
            )

            cur.execute(
                f"""
                WITH sample AS (
                    SELECT * FROM {from_clause} LIMIT %s
                )
                SELECT
                    COUNT(*)::bigint,
                    COALESCE(SUM(CASE WHEN {q_vec} IS NULL THEN 1 ELSE 0 END), 0)::bigint,
                    COALESCE(SUM({zero_expr}), 0)::bigint,
                    COALESCE(SUM({nan_expr}), 0)::bigint
                FROM sample
                """,
                (max(1, sample_size),),
            )
            s_count, null_cnt, zero_cnt, nan_cnt = [int(x) for x in cur.fetchone()]

            dup_cnt = 0
            if q_content and s_count > 0:
                cur.execute(
                    f"""
                    WITH sample AS (
                        SELECT md5(COALESCE({q_content}::text, '')) AS h
                        FROM {from_clause}
                        LIMIT %s
                    )
                    SELECT COALESCE(SUM(cnt - 1), 0)::bigint
                    FROM (SELECT h, COUNT(*) AS cnt FROM sample GROUP BY h HAVING COUNT(*) > 1) d
                    """,
                    (max(1, sample_size),),
                )
                dup_cnt = int(cur.fetchone()[0])

            # Fallback exact dimension inspection if column typmod didn't declare dims
            if dims is None and is_vector_or_half and s_count > 0:
                cur.execute(
                    f"SELECT vector_dims({q_vec}) FROM {q_table} WHERE {q_vec} IS NOT NULL LIMIT 1"
                )
                dim_row = cur.fetchone()
                if dim_row and dim_row[0] is not None:
                    dims = int(dim_row[0])

            sample_stats = SampleStats(
                sampled_rows=s_count,
                estimated_total_rows=est_total or s_count,
                null_vector_count=null_cnt,
                null_vector_pct=round((null_cnt / s_count) * 100.0, 2) if s_count else 0.0,
                zero_vector_count=zero_cnt,
                zero_vector_pct=round((zero_cnt / s_count) * 100.0, 2) if s_count else 0.0,
                nan_or_inf_count=nan_cnt,
                duplicate_content_count=dup_cnt,
                duplicate_content_pct=round((dup_cnt / s_count) * 100.0, 2) if s_count else 0.0,
            )

        findings: list[Finding] = []
        findings.extend(check_pgvector_version(extversion, pg_ver_num, settings))
        findings.extend(check_dimension_limits(col_type, dims))
        findings.extend(
            check_indexes_and_ops(
                table=table,
                vector_column=vector_column,
                vector_type=col_type,
                indexes=indexes,
                estimated_rows=sample_stats.estimated_total_rows,
                expected_metric=expected_metric,
                extversion=extversion,
            )
        )
        if null_cnt > 0:
            findings.append(
                Finding(
                    code="null_vectors_detected",
                    severity="warn",
                    message=f"{null_cnt} NULL vectors found in sample of {s_count} rows ({sample_stats.null_vector_pct}%).",
                )
            )
        if zero_cnt > 0:
            findings.append(
                Finding(
                    code="zero_vectors_detected",
                    severity="warn",
                    message=(
                        f"{zero_cnt} all-zero vectors found in sample ({sample_stats.zero_vector_pct}%). "
                        "Zero vectors are excluded from cosine HNSW/IVFFlat indexes."
                    ),
                )
            )
        if nan_cnt > 0:
            findings.append(
                Finding(
                    code="nan_inf_vectors_detected",
                    severity="critical",
                    message=f"{nan_cnt} vectors with NaN or Inf values detected in sample.",
                )
            )
        if dup_cnt > 0:
            findings.append(
                Finding(
                    code="duplicate_content_detected",
                    severity="warn",
                    message=(
                        f"{dup_cnt} duplicate content hashes detected in sample of {s_count} rows "
                        f"({sample_stats.duplicate_content_pct}%)."
                    ),
                )
            )

        return DiagnoseStoreResult(
            engine="pgvector",
            extversion=extversion,
            postgres_version=pg_ver,
            postgres_version_num=pg_ver_num,
            table=table,
            vector_column=vector_column,
            vector_type=col_type,
            dimensions=dims,
            indexes=indexes,
            sample_stats=sample_stats,
            settings=settings,
            findings=findings,
        )

    async def diagnose_store(
        self,
        table: str,
        vector_column: str,
        content_column: str | None = None,
        sample_size: int = 1000,
        expected_metric: DistanceMetric | None = None,
    ) -> DiagnoseStoreResult:
        return await asyncio.to_thread(
            self._diagnose_store_sync,
            table,
            vector_column,
            content_column,
            sample_size,
            expected_metric,
        )

    def _inspect_retrieval_sync(
        self,
        table: str,
        id_column: str,
        vector_column: str,
        content_column: str,
        query_vector: list[float],
        metric: DistanceMetric,
        metadata_columns: list[str] | None,
        where_clause: str | None,
        k: int,
        near_miss_k: int,
        mask_pii_enabled: bool,
    ) -> InspectRetrievalResult:
        q_table = quote_identifier(table, allow_schema=True)
        q_id = quote_identifier(id_column)
        q_vec = quote_identifier(vector_column)
        q_content = quote_identifier(content_column)
        meta_cols = metadata_columns or []
        q_meta = [quote_identifier(c) for c in meta_cols]
        op = METRIC_TO_OPERATOR[metric]

        where_sql = ""
        if where_clause:
            validated_where = validate_where_clause(where_clause)
            where_sql = f"WHERE {validated_where}"

        select_cols = [f"{q_id}::text", f"{q_content}::text", f"({q_vec} {op} %s::vector) AS distance"]
        select_cols.extend(q_meta)
        limit = max(1, k) + max(0, near_miss_k)
        vec_literal = _format_vector_literal(query_vector)

        sql = (
            f"SELECT {', '.join(select_cols)} "
            f"FROM {q_table} {where_sql} "
            f"ORDER BY {q_vec} {op} %s::vector "
            f"LIMIT %s"
        )

        with self._connect() as conn, conn.cursor() as cur:
            self._prepare_readonly_tx(cur)
            cur.execute(sql, (vec_literal, vec_literal, limit))
            rows = cur.fetchall()

        seen_hashes: set[str] = set()
        all_items: list[ChunkItem] = []
        for rank, row in enumerate(rows, start=1):
            doc_id = str(row[0])
            raw_content = "" if row[1] is None else str(row[1])
            dist = float(row[2]) if row[2] is not None else float("inf")
            score = round(distance_to_score(dist, metric), 6)
            flags = analyze_chunk_health(raw_content, seen_hashes=seen_hashes)
            safe_content = mask_pii(raw_content) if mask_pii_enabled else raw_content
            wrapped = wrap_untrusted_chunk(safe_content)
            metadata = {
                col: row[3 + idx]
                for idx, col in enumerate(meta_cols)
            }
            all_items.append(
                ChunkItem(
                    rank=rank,
                    id=doc_id,
                    distance=round(dist, 6),
                    score=score,
                    content=wrapped,
                    metadata=metadata,
                    flags=flags,
                )
            )

        chunks = all_items[:k]
        near_misses = all_items[k:] if near_miss_k > 0 else []
        score_diag = analyze_score_spread([c.score for c in chunks], metric)

        return InspectRetrievalResult(
            metric=metric,
            k=k,
            returned=len(chunks),
            chunks=chunks,
            near_misses=near_misses,
            score_diagnostics=score_diag,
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
        return await asyncio.to_thread(
            self._inspect_retrieval_sync,
            table,
            id_column,
            vector_column,
            content_column,
            query_vector,
            metric,
            metadata_columns,
            where_clause,
            k,
            near_miss_k,
            mask_pii_enabled,
        )

    def _explain_vector_query_sync(
        self,
        sql: str,
        params: list[Any] | None,
    ) -> ExplainQueryResult:
        validated_sql = validate_readonly_sql(sql)
        with self._connect() as conn, conn.cursor() as cur:
            self._prepare_readonly_tx(cur)
            cur.execute("SHOW server_version_num")
            pg_ver_num = int(cur.fetchone()[0])
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ext_row = cur.fetchone()
            parsed = parse_semver(str(ext_row[0])) if ext_row else None

            use_settings = pg_ver_num >= 120000 or (parsed is not None and parsed >= (1, 0, 0))
            explain_opts = (
                "ANALYZE, BUFFERS, SETTINGS, FORMAT JSON"
                if use_settings
                else "ANALYZE, BUFFERS, FORMAT JSON"
            )
            cur.execute(f"EXPLAIN ({explain_opts}) {validated_sql}", params or None)
            plan_raw = cur.fetchone()[0]
            if isinstance(plan_raw, str):
                plan_raw = json.loads(plan_raw)
        return analyze_explain_plan(plan_raw)

    async def explain_vector_query(
        self,
        sql: str,
        params: list[Any] | None = None,
    ) -> ExplainQueryResult:
        return await asyncio.to_thread(self._explain_vector_query_sync, sql, params)

    def _audit_ann_recall_sync(
        self,
        table: str,
        id_column: str,
        vector_column: str,
        query_vector: list[float],
        metric: DistanceMetric,
        where_clause: str | None,
        k: int,
    ) -> AuditAnnRecallResult:
        q_table = quote_identifier(table, allow_schema=True)
        q_id = quote_identifier(id_column)
        q_vec = quote_identifier(vector_column)
        op = METRIC_TO_OPERATOR[metric]

        where_sql = ""
        if where_clause:
            where_sql = f"WHERE {validate_where_clause(where_clause)}"

        vec_literal = _format_vector_literal(query_vector)
        sql = (
            f"SELECT {q_id}::text FROM {q_table} {where_sql} "
            f"ORDER BY {q_vec} {op} %s::vector LIMIT %s"
        )

        with self._connect() as conn, conn.cursor() as cur:
            self._prepare_readonly_tx(cur)
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ext_row = cur.fetchone()
            extversion = str(ext_row[0]) if ext_row else None
            settings = self._read_settings(cur)

            t0 = time.perf_counter()
            cur.execute(sql, (vec_literal, k))
            ann_ids = [str(r[0]) for r in cur.fetchall()]
            ann_ms = (time.perf_counter() - t0) * 1000.0

            cur.execute("SET LOCAL enable_indexscan = off")
            cur.execute("SET LOCAL enable_bitmapscan = off")

            t1 = time.perf_counter()
            cur.execute(sql, (vec_literal, k))
            exact_ids = [str(r[0]) for r in cur.fetchall()]
            exact_ms = (time.perf_counter() - t1) * 1000.0

        exact_set = set(exact_ids)
        ann_set = set(ann_ids)
        recall = (len(ann_set & exact_set) / len(exact_set)) if exact_set else 1.0
        shortfall = max(0, min(k, len(exact_ids)) - len(ann_ids))
        missed = [doc_id for doc_id in exact_ids if doc_id not in ann_set]

        recommendations = build_recall_recommendations(
            recall_at_k=recall,
            shortfall=shortfall,
            has_filter=bool(where_clause),
            ann_latency_ms=ann_ms,
            exact_latency_ms=exact_ms,
            extversion=extversion,
            settings_snapshot=settings,
        )

        return AuditAnnRecallResult(
            metric=metric,
            k=k,
            where_clause=where_clause,
            ann_returned=len(ann_ids),
            exact_returned=len(exact_ids),
            shortfall=shortfall,
            recall_at_k=round(recall, 6),
            ann_latency_ms=round(ann_ms, 3),
            exact_latency_ms=round(exact_ms, 3),
            latency_delta_ms=round(ann_ms - exact_ms, 3),
            ann_ids=ann_ids,
            exact_ids=exact_ids,
            missed_ids=missed,
            settings_snapshot=settings,
            recommendations=recommendations,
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
        return await asyncio.to_thread(
            self._audit_ann_recall_sync,
            table,
            id_column,
            vector_column,
            query_vector,
            metric,
            where_clause,
            k,
        )

    def _search_ids_sync(
        self,
        table: str,
        id_column: str,
        vector_column: str,
        query_vector: list[float],
        metric: DistanceMetric,
        where_clause: str | None,
        k: int,
        exact: bool,
    ) -> tuple[list[str], float]:
        q_table = quote_identifier(table, allow_schema=True)
        q_id = quote_identifier(id_column)
        q_vec = quote_identifier(vector_column)
        op = METRIC_TO_OPERATOR[metric]

        where_sql = ""
        if where_clause:
            where_sql = f"WHERE {validate_where_clause(where_clause)}"

        vec_literal = _format_vector_literal(query_vector)
        sql = (
            f"SELECT {q_id}::text FROM {q_table} {where_sql} "
            f"ORDER BY {q_vec} {op} %s::vector LIMIT %s"
        )

        with self._connect() as conn, conn.cursor() as cur:
            self._prepare_readonly_tx(cur)
            if exact:
                cur.execute("SET LOCAL enable_indexscan = off")
                cur.execute("SET LOCAL enable_bitmapscan = off")
            t0 = time.perf_counter()
            cur.execute(sql, (vec_literal, k))
            ids = [str(r[0]) for r in cur.fetchall()]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ids, elapsed_ms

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
        return await asyncio.to_thread(
            self._search_ids_sync,
            table,
            id_column,
            vector_column,
            query_vector,
            metric,
            where_clause,
            k,
            exact,
        )

    async def close(self) -> None:
        return None
