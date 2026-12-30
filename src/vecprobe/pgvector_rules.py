"""Version-aware pgvector diagnostic rules, plan parser, and SET LOCAL recommendations.

Pure Python module with zero database I/O so every version branch and rule is unit-testable.
"""

from __future__ import annotations

import re
from typing import Any

from vecprobe.models import DistanceMetric, ExplainQueryResult, Finding, IndexInfo

# Dimension limits enforced by pgvector index methods.
DIMENSION_LIMITS: dict[str, tuple[int, int | None]] = {
    "vector": (2000, 16000),      # (max_indexed, max_stored)
    "halfvec": (4000, 16000),
    "bit": (64000, None),
    "sparsevec": (1000, 16000),   # max non-zero indexed elements
}

METRIC_TO_OPERATOR: dict[DistanceMetric, str] = {
    "l2": "<->",
    "cosine": "<=>",
    "ip": "<#>",
}

METRIC_TO_OPCLASS_SUFFIX: dict[DistanceMetric, str] = {
    "l2": "l2_ops",
    "cosine": "cosine_ops",
    "ip": "ip_ops",
}

_VERSION_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")
_OPCLASS_RE = re.compile(r"\b((?:vector|halfvec|bit|sparsevec)_[a-z0-9_]+_ops)\b", re.IGNORECASE)
_WITH_OPTIONS_RE = re.compile(r"\bWITH\s*\(([^)]+)\)", re.IGNORECASE)


def parse_semver(version_str: str | None) -> tuple[int, int, int] | None:
    """Parse a pgvector extversion string into (major, minor, patch)."""
    if not version_str:
        return None
    match = _VERSION_RE.search(version_str)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


def parse_index_opclass(indexdef: str) -> str | None:
    match = _OPCLASS_RE.search(indexdef)
    return match.group(1).lower() if match else None


def parse_index_options(indexdef: str) -> dict[str, str]:
    match = _WITH_OPTIONS_RE.search(indexdef)
    if not match:
        return {}
    opts: dict[str, str] = {}
    for pair in match.group(1).split(","):
        if "=" in pair:
            key, val = pair.split("=", 1)
            opts[key.strip().lower()] = val.strip().strip("'\"")
    return opts


def check_pgvector_version(
    extversion: str | None,
    pg_version_num: int | None = None,
    settings: dict[str, str] | None = None,
) -> list[Finding]:
    """Generate version-aware findings for pgvector 1.0.0 vs 0.8.x vs older releases."""
    findings: list[Finding] = []
    parsed = parse_semver(extversion)
    if parsed is None:
        findings.append(
            Finding(
                code="pgvector_version_unknown",
                severity="warn",
                message="Could not determine installed pgvector extension version.",
            )
        )
        return findings

    settings = settings or {}
    if parsed >= (1, 0, 0):
        if pg_version_num is not None and pg_version_num < 150000:
            findings.append(
                Finding(
                    code="pgvector_pg_version_incompatible",
                    severity="critical",
                    message=(
                        f"pgvector {extversion} requires PostgreSQL 15+ "
                        f"(detected server_version_num={pg_version_num})."
                    ),
                )
            )
        iterative = settings.get("hnsw.iterative_scan", "strict_order")
        if iterative == "strict_order":
            findings.append(
                Finding(
                    code="pgvector_1_strict_order_default",
                    severity="ok",
                    message=(
                        f"pgvector {extversion} enables hnsw.iterative_scan='strict_order' by default "
                        "and sets ivfflat.probes=-1 (sqrt(lists)). Note: distance-filtered queries "
                        "('WHERE embedding <-> $1 < threshold ORDER BY ... LIMIT k') can see latency "
                        "regressions under strict_order."
                    ),
                    remediation_sql="SET LOCAL hnsw.iterative_scan = 'relaxed_order';",
                )
            )
        else:
            findings.append(
                Finding(
                    code="pgvector_version_current",
                    severity="ok",
                    message=f"pgvector {extversion} is current (hnsw.iterative_scan={iterative}).",
                )
            )
        return findings

    # 0.8.x branch (widely deployed on Cloud SQL / RDS / Neon)
    if parsed >= (0, 8, 0):
        if parsed < (0, 8, 3):
            findings.append(
                Finding(
                    code="pgvector_hnsw_vacuum_advisory",
                    severity="warn",
                    message=(
                        f"pgvector {extversion} is older than 0.8.3, which fixed possible HNSW "
                        "vacuuming corruption. Consider upgrading to 0.8.7+ or 1.0.0."
                    ),
                )
            )
        if parsed < (0, 8, 7):
            findings.append(
                Finding(
                    code="pgvector_cve_2026_103484",
                    severity="warn",
                    message=(
                        f"pgvector {extversion} is older than 0.8.7, which fixed IVFFlat buffer "
                        "overflow CVE-2026-103484. Plan an upgrade to 0.8.7+ or 1.0.0."
                    ),
                )
            )
        iterative = settings.get("hnsw.iterative_scan", "off")
        if iterative == "off":
            findings.append(
                Finding(
                    code="hnsw_iterative_scan_off",
                    severity="warn",
                    message=(
                        f"pgvector {extversion} defaults hnsw.iterative_scan to 'off'. Filtered ANN "
                        "queries may return fewer rows than LIMIT k. Enable per transaction with "
                        "SET LOCAL when filtering."
                    ),
                    remediation_sql="SET LOCAL hnsw.iterative_scan = 'relaxed_order';",
                )
            )
        return findings

    # < 0.8.0
    findings.append(
        Finding(
            code="pgvector_outdated",
            severity="warn",
            message=(
                f"pgvector {extversion} predates iterative index scans (0.8.0+), "
                "CVE-2026-103484 fix (0.8.7), and 1.0.0 defaults. Upgrade recommended."
            ),
        )
    )
    return findings


def check_dimension_limits(vector_type: str | None, dims: int | None) -> list[Finding]:
    """Validate column dimensions against pgvector indexable and storage limits."""
    if not vector_type or dims is None:
        return []
    base_type = vector_type.lower().split("(")[0].strip()
    limits = DIMENSION_LIMITS.get(base_type)
    if not limits:
        return []

    max_indexed, max_stored = limits
    findings: list[Finding] = []
    if max_stored is not None and dims > max_stored:
        findings.append(
            Finding(
                code="vector_dim_exceeds_storage_limit",
                severity="critical",
                message=f"{base_type}({dims}) exceeds maximum storable dimensions ({max_stored}).",
            )
        )
    elif dims > max_indexed:
        suggestion = (
            "Consider casting/storing as halfvec (max 4,000 indexed dims, halves index size) "
            "or bit binary quantization (max 64,000 indexed dims)."
            if base_type == "vector"
            else f"Reduce dimensions below {max_indexed} or use binary quantization (bit, max 64,000 dims)."
        )
        findings.append(
            Finding(
                code="vector_dim_unindexable",
                severity="critical",
                message=(
                    f"{base_type}({dims}) exceeds the {max_indexed:,}-dimension index limit "
                    f"for {base_type}; ANN indexes cannot be built on this column. {suggestion}"
                ),
            )
        )
    return findings


def check_indexes_and_ops(
    table: str,
    vector_column: str,
    vector_type: str | None,
    indexes: list[IndexInfo],
    estimated_rows: int,
    expected_metric: DistanceMetric | None = None,
    extversion: str | None = None,
) -> list[Finding]:
    """Check presence of ANN indexes, operator-class alignment, and IVFFlat lists sizing."""
    findings: list[Finding] = []
    ann_indexes = [idx for idx in indexes if idx.method.lower() in {"hnsw", "ivfflat"}]

    if not ann_indexes:
        base_type = (vector_type or "vector").lower().split("(")[0].strip()
        opclass_prefix = base_type if base_type in DIMENSION_LIMITS else "vector"
        metric_suffix = METRIC_TO_OPCLASS_SUFFIX[expected_metric or "cosine"]
        findings.append(
            Finding(
                code="missing_ann_index",
                severity="critical" if estimated_rows >= 1000 else "warn",
                message=(
                    f"No HNSW or IVFFlat index found on {table}.{vector_column} "
                    f"(estimated_rows={estimated_rows:,}). Queries will run sequential scans."
                ),
                remediation_sql=(
                    f"CREATE INDEX CONCURRENTLY ON {table} "
                    f"USING hnsw ({vector_column} {opclass_prefix}_{metric_suffix});"
                ),
            )
        )
        return findings

    base_type = (vector_type or "vector").lower().split("(")[0].strip()
    for idx in ann_indexes:
        if idx.opclass and base_type in DIMENSION_LIMITS:
            expected_prefix = f"{base_type}_"
            if not idx.opclass.startswith(expected_prefix):
                findings.append(
                    Finding(
                        code="opclass_type_mismatch",
                        severity="critical",
                        message=(
                            f"Index {idx.name} uses opclass {idx.opclass!r} which does not match "
                            f"column type {base_type!r}."
                        ),
                    )
                )
        if expected_metric is not None and idx.opclass:
            expected_suffix = METRIC_TO_OPCLASS_SUFFIX[expected_metric]
            if not idx.opclass.endswith(expected_suffix):
                findings.append(
                    Finding(
                        code="opclass_metric_mismatch",
                        severity="warn",
                        message=(
                            f"Index {idx.name} uses {idx.opclass!r}, which will NOT be used for "
                            f"{expected_metric} ({METRIC_TO_OPERATOR[expected_metric]}) queries."
                        ),
                        remediation_sql=(
                            f"CREATE INDEX CONCURRENTLY ON {table} "
                            f"USING {idx.method} ({vector_column} {base_type}_{expected_suffix});"
                        ),
                    )
                )
        if idx.method.lower() == "ivfflat":
            lists_raw = idx.options.get("lists")
            if lists_raw and lists_raw.isdigit() and estimated_rows > 0:
                lists = int(lists_raw)
                recommended = max(1, int(estimated_rows**0.5)) if estimated_rows < 1_000_000 else max(1, estimated_rows // 1000)
                if estimated_rows >= 10_000 and lists < max(1, recommended // 4):
                    findings.append(
                        Finding(
                            code="ivfflat_lists_stale",
                            severity="warn",
                            message=(
                                f"IVFFlat index {idx.name} has lists={lists} for ~{estimated_rows:,} rows "
                                f"(rule of thumb ~{recommended}). Rebuild or consider migrating to HNSW."
                            ),
                        )
                    )
            parsed_ver = parse_semver(extversion)
            if parsed_ver is not None and parsed_ver < (1, 0, 0):
                findings.append(
                    Finding(
                        code="ivfflat_consider_hnsw",
                        severity="ok",
                        message=(
                            f"Index {idx.name} uses IVFFlat on pgvector {extversion}. "
                            "HNSW generally gives better recall/latency without list tuning."
                        ),
                    )
                )

    return findings


def _walk_plan_node(
    node: dict[str, Any],
    scan_types: list[str],
    index_names: list[str],
    counters: dict[str, int],
) -> None:
    node_type = node.get("Node Type")
    if isinstance(node_type, str):
        if "Scan" in node_type and node_type not in scan_types:
            scan_types.append(node_type)
    idx_name = node.get("Index Name")
    if isinstance(idx_name, str) and idx_name not in index_names:
        index_names.append(idx_name)
    counters["rows_removed"] += int(node.get("Rows Removed by Filter", 0) or 0)
    counters["shared_hit"] += int(node.get("Shared Hit Blocks", 0) or 0)
    counters["shared_read"] += int(node.get("Shared Read Blocks", 0) or 0)
    for child in node.get("Plans", []) or []:
        if isinstance(child, dict):
            _walk_plan_node(child, scan_types, index_names, counters)


def analyze_explain_plan(plan_payload: dict[str, Any] | list[dict[str, Any]]) -> ExplainQueryResult:
    """Parse PostgreSQL EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) output into diagnostics."""
    root = plan_payload[0] if isinstance(plan_payload, list) and plan_payload else plan_payload
    if not isinstance(root, dict):
        return ExplainQueryResult(
            findings=[
                Finding(
                    code="explain_parse_error",
                    severity="warn",
                    message="Unexpected EXPLAIN JSON structure.",
                )
            ]
        )

    plan_node = root.get("Plan", {})
    scan_types: list[str] = []
    index_names: list[str] = []
    counters = {"rows_removed": 0, "shared_hit": 0, "shared_read": 0}
    if isinstance(plan_node, dict):
        _walk_plan_node(plan_node, scan_types, index_names, counters)

    raw_settings = root.get("Settings") or {}
    settings = {str(k): str(v) for k, v in raw_settings.items()} if isinstance(raw_settings, dict) else {}

    findings: list[Finding] = []
    if any(st == "Seq Scan" for st in scan_types) and not any("Index" in st for st in scan_types):
        findings.append(
            Finding(
                code="seq_scan_fallback",
                severity="warn",
                message=(
                    "Query used a Sequential Scan instead of an ANN index. Common causes: missing "
                    "index, operator-class mismatch (<->/<=>/<#>), low table row count, or highly "
                    "selective WHERE filter."
                ),
            )
        )
    if counters["rows_removed"] > 1000:
        findings.append(
            Finding(
                code="high_rows_removed_by_filter",
                severity="warn",
                message=(
                    f"{counters['rows_removed']:,} rows were removed by post-scan filtering. "
                    "Consider a partial HNSW index, partitioning, or SET LOCAL hnsw.iterative_scan."
                ),
            )
        )

    return ExplainQueryResult(
        execution_time_ms=root.get("Execution Time"),
        planning_time_ms=root.get("Planning Time"),
        scan_types=scan_types,
        index_names=index_names,
        rows_removed_by_filter=counters["rows_removed"],
        shared_hit_blocks=counters["shared_hit"],
        shared_read_blocks=counters["shared_read"],
        settings=settings,
        findings=findings,
        raw_plan=root,
    )


def build_recall_recommendations(
    recall_at_k: float,
    shortfall: int,
    has_filter: bool,
    ann_latency_ms: float,
    exact_latency_ms: float,
    extversion: str | None = None,
    settings_snapshot: dict[str, str] | None = None,
) -> list[Finding]:
    """Produce concrete SET LOCAL and indexing guidance from an audit_ann_recall run."""
    settings = settings_snapshot or {}
    recs: list[Finding] = []

    if recall_at_k >= 0.98 and shortfall == 0:
        recs.append(
            Finding(
                code="ann_recall_healthy",
                severity="ok",
                message=f"ANN Recall@k is healthy ({recall_at_k:.3f}) with no row shortfall.",
            )
        )
        return recs

    iterative = settings.get("hnsw.iterative_scan", "unknown")
    if has_filter and (shortfall > 0 or recall_at_k < 0.90):
        recs.append(
            Finding(
                code="filtered_recall_collapse",
                severity="critical" if shortfall > 0 or recall_at_k < 0.70 else "warn",
                message=(
                    f"Filtered ANN query returned shortfall={shortfall} and Recall@k={recall_at_k:.3f} "
                    f"(hnsw.iterative_scan={iterative}). Try relaxed_order inside a transaction "
                    "using SET LOCAL (never session-level SET on pooled connections)."
                ),
                remediation_sql="SET LOCAL hnsw.iterative_scan = 'relaxed_order';",
            )
        )
        recs.append(
            Finding(
                code="consider_partial_hnsw_index",
                severity="warn",
                message=(
                    "For skewed or multi-tenant filters (e.g., 0.5%–5% selectivity), a partial HNSW "
                    "index per hot tenant/partition typically achieves ~0.98+ recall at low latency."
                ),
            )
        )
        if exact_latency_ms > 0 and exact_latency_ms <= max(50.0, ann_latency_ms):
            recs.append(
                Finding(
                    code="exact_scan_competitive",
                    severity="ok",
                    message=(
                        f"Exact scan ({exact_latency_ms:.1f} ms) was as fast or faster than ANN "
                        f"({ann_latency_ms:.1f} ms) on this filter. Consider a B-tree index on the "
                        "filter column plus SET LOCAL enable_indexscan = off for ultra-selective filters."
                    ),
                    remediation_sql="SET LOCAL enable_indexscan = off;",
                )
            )
    elif recall_at_k < 0.95:
        recs.append(
            Finding(
                code="increase_ef_search",
                severity="warn",
                message=(
                    f"ANN Recall@k is {recall_at_k:.3f}. Increasing hnsw.ef_search inside the "
                    "transaction via SET LOCAL (e.g., 100–200) trades modest latency for higher recall."
                ),
                remediation_sql="SET LOCAL hnsw.ef_search = 100;",
            )
        )

    parsed = parse_semver(extversion)
    if parsed is not None and parsed >= (1, 0, 0) and settings.get("hnsw.iterative_scan") == "strict_order":
        recs.append(
            Finding(
                code="relaxed_vs_strict_order",
                severity="ok",
                message=(
                    "pgvector 1.0+ defaults hnsw.iterative_scan to 'strict_order'. On filtered "
                    "queries, 'relaxed_order' often improves recall and latency."
                ),
                remediation_sql="SET LOCAL hnsw.iterative_scan = 'relaxed_order';",
            )
        )

    return recs
