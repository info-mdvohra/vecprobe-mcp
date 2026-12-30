from datetime import datetime, timezone

from vecprobe.models import BenchmarkResult, BenchmarkSummary, QueryEvalResult
from vecprobe.store import RunStore


def _make_run(run_id: str, label: str, q1_mrr: float, q2_mrr: float) -> BenchmarkResult:
    results = [
        QueryEvalResult(
            query_id="q1",
            expected_ids=["a"],
            retrieved_ids=["a"] if q1_mrr == 1.0 else ["x", "a"],
            precision_at_k=0.5,
            recall_at_k=1.0,
            hit_at_k=1.0,
            reciprocal_rank=q1_mrr,
            ndcg_at_k=q1_mrr,
            latency_ms=5.0,
        ),
        QueryEvalResult(
            query_id="q2",
            expected_ids=["b"],
            retrieved_ids=["b"] if q2_mrr == 1.0 else ["y"],
            precision_at_k=0.5 if q2_mrr == 1.0 else 0.0,
            recall_at_k=1.0 if q2_mrr == 1.0 else 0.0,
            hit_at_k=1.0 if q2_mrr == 1.0 else 0.0,
            reciprocal_rank=q2_mrr,
            ndcg_at_k=q2_mrr,
            latency_ms=8.0,
            miss_reason=None if q2_mrr == 1.0 else "INDEX_RECALL_LOSS",
        ),
    ]
    summary = BenchmarkSummary(
        total_queries=2,
        k=2,
        precision_at_k=0.5,
        recall_at_k=(1.0 + (1.0 if q2_mrr == 1.0 else 0.0)) / 2,
        hit_at_k=(1.0 + (1.0 if q2_mrr == 1.0 else 0.0)) / 2,
        mrr=(q1_mrr + q2_mrr) / 2,
        ndcg_at_k=(q1_mrr + q2_mrr) / 2,
        p50_latency_ms=6.5,
        p95_latency_ms=7.85,
        miss_counts={} if q2_mrr == 1.0 else {"INDEX_RECALL_LOSS": 1},
    )
    return BenchmarkResult(
        run_id=run_id,
        label=label,
        created_at=datetime.now(timezone.utc),
        table="docs",
        metric="cosine",
        k=2,
        summary=summary,
        results=results,
    )


def test_store_save_load_and_diff(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    try:
        r1 = _make_run("base01", "baseline", 0.5, 1.0)
        r2 = _make_run("cand02", "candidate", 1.0, 0.0)
        store.save_run(r1)
        store.save_run(r2)

        loaded = store.get_run("base01")
        assert loaded.label == "baseline"
        assert len(store.list_runs()) == 2

        diff = store.diff_runs("base01", "cand02")
        assert [q.query_id for q in diff.improved] == ["q1"]
        assert [q.query_id for q in diff.regressed] == ["q2"]
        assert diff.metric_deltas["mrr"] == -0.25
        assert diff.regressed[0].candidate_miss_reason == "INDEX_RECALL_LOSS"
    finally:
        store.close()
