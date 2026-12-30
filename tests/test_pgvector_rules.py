from vecprobe.models import IndexInfo
from vecprobe.pgvector_rules import (
    analyze_explain_plan,
    build_recall_recommendations,
    check_dimension_limits,
    check_indexes_and_ops,
    check_pgvector_version,
    parse_semver,
)


def test_parse_semver():
    assert parse_semver("1.0.0") == (1, 0, 0)
    assert parse_semver("0.8.7") == (0, 8, 7)
    assert parse_semver("0.8") == (0, 8, 0)
    assert parse_semver(None) is None


def test_version_aware_findings_1_0_vs_0_8():
    # pgvector 1.0.0 on PG 14 -> critical incompatibility
    f_incompat = check_pgvector_version("1.0.0", pg_version_num=140012)
    assert any(f.code == "pgvector_pg_version_incompatible" and f.severity == "critical" for f in f_incompat)

    # pgvector 1.0.0 on PG 16 -> notes strict_order default caveat
    f_1 = check_pgvector_version("1.0.0", pg_version_num=160004, settings={"hnsw.iterative_scan": "strict_order"})
    assert any(f.code == "pgvector_1_strict_order_default" for f in f_1)

    # pgvector 0.8.2 -> warns CVE-2026-103484 + vacuum advisory + iterative_scan off
    f_082 = check_pgvector_version("0.8.2", pg_version_num=160004, settings={"hnsw.iterative_scan": "off"})
    codes = {f.code for f in f_082}
    assert "pgvector_cve_2026_103484" in codes
    assert "pgvector_hnsw_vacuum_advisory" in codes
    assert "hnsw_iterative_scan_off" in codes

    # pgvector 0.8.7 -> no CVE warning
    f_087 = check_pgvector_version("0.8.7", pg_version_num=160004, settings={"hnsw.iterative_scan": "relaxed_order"})
    codes_087 = {f.code for f in f_087}
    assert "pgvector_cve_2026_103484" not in codes_087
    assert "hnsw_iterative_scan_off" not in codes_087


def test_dimension_limits():
    assert any(f.code == "vector_dim_unindexable" for f in check_dimension_limits("vector(3072)", 3072))
    assert check_dimension_limits("halfvec(3072)", 3072) == []
    assert any(f.code == "vector_dim_unindexable" for f in check_dimension_limits("halfvec(4096)", 4096))
    assert check_dimension_limits("bit(32000)", 32000) == []
    assert any(f.code == "vector_dim_unindexable" for f in check_dimension_limits("sparsevec(1500)", 1500))


def test_indexes_and_opclass_checks():
    missing = check_indexes_and_ops("docs", "embedding", "vector(1536)", [], 5000, "cosine", "0.8.7")
    assert any(f.code == "missing_ann_index" and f.severity == "critical" for f in missing)

    wrong_op = IndexInfo(
        name="docs_emb_idx",
        method="hnsw",
        opclass="vector_l2_ops",
        definition="CREATE INDEX docs_emb_idx ON docs USING hnsw (embedding vector_l2_ops)",
    )
    findings = check_indexes_and_ops("docs", "embedding", "vector(1536)", [wrong_op], 5000, "cosine", "1.0.0")
    assert any(f.code == "opclass_metric_mismatch" for f in findings)


def test_analyze_explain_plan():
    plan = [
        {
            "Execution Time": 14.2,
            "Planning Time": 0.4,
            "Settings": {"hnsw.iterative_scan": "strict_order"},
            "Plan": {
                "Node Type": "Limit",
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Rows Removed by Filter": 2500,
                        "Shared Hit Blocks": 100,
                        "Shared Read Blocks": 40,
                    }
                ],
            },
        }
    ]
    res = analyze_explain_plan(plan)
    assert res.execution_time_ms == 14.2
    assert res.rows_removed_by_filter == 2500
    assert res.settings["hnsw.iterative_scan"] == "strict_order"
    codes = {f.code for f in res.findings}
    assert "seq_scan_fallback" in codes
    assert "high_rows_removed_by_filter" in codes


def test_recall_recommendations_use_set_local():
    recs = build_recall_recommendations(
        recall_at_k=0.25,
        shortfall=7,
        has_filter=True,
        ann_latency_ms=40.0,
        exact_latency_ms=20.0,
        extversion="0.8.7",
        settings_snapshot={"hnsw.iterative_scan": "off"},
    )
    sqls = [r.remediation_sql for r in recs if r.remediation_sql]
    assert all("SET LOCAL" in s for s in sqls)
    assert any(r.code == "filtered_recall_collapse" for r in recs)
    assert any(r.code == "exact_scan_competitive" for r in recs)
