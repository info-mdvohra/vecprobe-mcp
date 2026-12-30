"""Local SQLite store for benchmark snapshots and diffs (.vecprobe/runs.db)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vecprobe.models import (
    BenchmarkDiff,
    BenchmarkResult,
    BenchmarkSummary,
    QueryDiffItem,
    QueryEvalResult,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS benchmark_runs (
    run_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    created_at TEXT NOT NULL,
    table_name TEXT NOT NULL,
    metric TEXT NOT NULL,
    k INTEGER NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS query_results (
    run_id TEXT NOT NULL,
    query_id TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (run_id, query_id),
    FOREIGN KEY (run_id) REFERENCES benchmark_runs(run_id) ON DELETE CASCADE
);
"""


class RunStore:
    """SQLite persistence layer for deterministic retrieval benchmarks."""

    def __init__(self, db_path: str | Path = ".vecprobe/runs.db") -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if str(self.db_path) != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def save_run(self, result: BenchmarkResult) -> str:
        created_at = (
            result.created_at.astimezone(timezone.utc).isoformat()
            if result.created_at.tzinfo
            else result.created_at.replace(tzinfo=timezone.utc).isoformat()
        )
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO benchmark_runs
                    (run_id, label, created_at, table_name, metric, k, summary_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.label,
                    created_at,
                    result.table,
                    result.metric,
                    result.k,
                    result.summary.model_dump_json(),
                ),
            )
            self._conn.execute("DELETE FROM query_results WHERE run_id = ?", (result.run_id,))
            self._conn.executemany(
                """
                INSERT INTO query_results (run_id, query_id, result_json)
                VALUES (?, ?, ?)
                """,
                [
                    (result.run_id, q.query_id, q.model_dump_json())
                    for q in result.results
                ],
            )
        return result.run_id

    def get_run(self, run_id: str) -> BenchmarkResult:
        row = self._conn.execute(
            "SELECT * FROM benchmark_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Benchmark run not found: {run_id!r}")

        q_rows = self._conn.execute(
            "SELECT result_json FROM query_results WHERE run_id = ? ORDER BY query_id",
            (run_id,),
        ).fetchall()
        results = [QueryEvalResult.model_validate_json(r["result_json"]) for r in q_rows]
        summary = BenchmarkSummary.model_validate_json(row["summary_json"])
        return BenchmarkResult(
            run_id=row["run_id"],
            label=row["label"],
            created_at=datetime.fromisoformat(row["created_at"]),
            table=row["table_name"],
            metric=row["metric"],
            k=row["k"],
            summary=summary,
            results=results,
        )

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT run_id, label, created_at, table_name, metric, k, summary_json
            FROM benchmark_runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "label": r["label"],
                "created_at": r["created_at"],
                "table": r["table_name"],
                "metric": r["metric"],
                "k": r["k"],
                "summary": json.loads(r["summary_json"]),
            }
            for r in rows
        ]

    def diff_runs(self, baseline_run_id: str, candidate_run_id: str) -> BenchmarkDiff:
        base = self.get_run(baseline_run_id)
        cand = self.get_run(candidate_run_id)

        def _delta(a: float, b: float) -> float:
            return round(b - a, 6)

        metric_deltas = {
            "precision_at_k": _delta(base.summary.precision_at_k, cand.summary.precision_at_k),
            "recall_at_k": _delta(base.summary.recall_at_k, cand.summary.recall_at_k),
            "hit_at_k": _delta(base.summary.hit_at_k, cand.summary.hit_at_k),
            "mrr": _delta(base.summary.mrr, cand.summary.mrr),
            "ndcg_at_k": _delta(base.summary.ndcg_at_k, cand.summary.ndcg_at_k),
            "p50_latency_ms": _delta(base.summary.p50_latency_ms, cand.summary.p50_latency_ms),
            "p95_latency_ms": _delta(base.summary.p95_latency_ms, cand.summary.p95_latency_ms),
        }

        base_map = {q.query_id: q for q in base.results}
        cand_map = {q.query_id: q for q in cand.results}
        common_ids = sorted(set(base_map) & set(cand_map))

        improved: list[QueryDiffItem] = []
        regressed: list[QueryDiffItem] = []
        unchanged = 0
        eps = 1e-6

        for qid in common_ids:
            bq = base_map[qid]
            cq = cand_map[qid]
            mrr_delta = _delta(bq.reciprocal_rank, cq.reciprocal_rank)
            recall_delta = _delta(bq.recall_at_k, cq.recall_at_k)
            item = QueryDiffItem(
                query_id=qid,
                baseline_mrr=bq.reciprocal_rank,
                candidate_mrr=cq.reciprocal_rank,
                mrr_delta=mrr_delta,
                baseline_recall=bq.recall_at_k,
                candidate_recall=cq.recall_at_k,
                recall_delta=recall_delta,
                baseline_miss_reason=bq.miss_reason,
                candidate_miss_reason=cq.miss_reason,
            )
            if mrr_delta > eps or recall_delta > eps:
                improved.append(item)
            elif mrr_delta < -eps or recall_delta < -eps:
                regressed.append(item)
            else:
                unchanged += 1

        return BenchmarkDiff(
            baseline_run_id=base.run_id,
            candidate_run_id=cand.run_id,
            baseline_label=base.label,
            candidate_label=cand.label,
            metric_deltas=metric_deltas,
            improved=improved,
            regressed=regressed,
            unchanged_count=unchanged,
        )
