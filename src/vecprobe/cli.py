"""CLI entrypoint for vecprobe-mcp: `vecprobe serve`, `vecprobe bench`, `vecprobe diff`."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Sequence

from vecprobe.adapters.pgvector import PgVectorAdapter
from vecprobe.benchmark import run_benchmark
from vecprobe.config import VecProbeConfig
from vecprobe.embedders import build_embedder
from vecprobe.server import run_server
from vecprobe.store import RunStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vecprobe",
        description="Read-only MCP server & CI regression gate for vector stores and RAG pipelines.",
    )
    sub = parser.add_subparsers(dest="command")

    # serve
    p_serve = sub.add_parser("serve", help="Run the vecprobe-mcp server.")
    p_serve.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)

    # bench
    p_bench = sub.add_parser("bench", help="Run a golden benchmark and optionally gate CI.")
    p_bench.add_argument("--golden", required=True, help="Path to JSON/YAML golden dataset.")
    p_bench.add_argument("--table", required=True, help="Target table name (e.g. docs or public.docs).")
    p_bench.add_argument("--id-col", required=True, help="Document/chunk ID column name.")
    p_bench.add_argument("--vector-col", required=True, help="Vector embedding column name.")
    p_bench.add_argument("--metric", choices=["cosine", "l2", "ip"], default="cosine")
    p_bench.add_argument("--k", type=int, default=5)
    p_bench.add_argument("--label", default="default")
    p_bench.add_argument("--fail-under-mrr", type=float, default=None)
    p_bench.add_argument("--fail-under-recall", type=float, default=None)
    p_bench.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON result.")

    # diff
    p_diff = sub.add_parser("diff", help="Diff two saved SQLite benchmark runs.")
    p_diff.add_argument("--baseline", required=True)
    p_diff.add_argument("--candidate", required=True)
    return parser


def evaluate_gate(mrr: float, recall_at_k: float, fail_under_mrr: float | None, fail_under_recall: float | None) -> tuple[bool, list[str]]:
    """Return (passed, failure_messages) for CI threshold flags."""
    failures: list[str] = []
    if fail_under_mrr is not None and mrr < fail_under_mrr:
        failures.append(f"MRR {mrr:.4f} < --fail-under-mrr {fail_under_mrr:.4f}")
    if fail_under_recall is not None and recall_at_k < fail_under_recall:
        failures.append(f"Recall@k {recall_at_k:.4f} < --fail-under-recall {fail_under_recall:.4f}")
    return (len(failures) == 0, failures)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    # Default to `serve` when invoked with no subcommand (e.g., `uvx vecprobe-mcp[pgvector]`).
    if args.command is None or args.command == "serve":
        transport = getattr(args, "transport", "stdio")
        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 8080)
        run_server(transport=transport, host=host, port=port)
        return 0

    config = VecProbeConfig.from_env()
    store = RunStore(config.db_path)

    if args.command == "diff":
        try:
            diff = store.diff_runs(args.baseline, args.candidate)
            print(json.dumps(diff.model_dump(mode="json"), indent=2))
            return 0
        finally:
            store.close()

    if args.command == "bench":
        if not config.dsn:
            print("Error: VECPROBE_DSN must be set to run benchmarks.", file=sys.stderr)
            store.close()
            return 2
        adapter = PgVectorAdapter(dsn=config.dsn, statement_timeout_ms=config.statement_timeout_ms)
        embedder = build_embedder(config)
        try:
            result = asyncio.run(
                run_benchmark(
                    adapter=adapter,
                    embedder=embedder,
                    store=store,
                    golden_path=args.golden,
                    table=args.table,
                    id_column=args.id_col,
                    vector_column=args.vector_col,
                    metric=args.metric,
                    k=args.k,
                    label=args.label,
                )
            )
        finally:
            store.close()

        if args.as_json:
            print(json.dumps(result.model_dump(mode="json"), indent=2))
        else:
            s = result.summary
            print(
                f"Run {result.run_id} ({result.label}) | queries={s.total_queries} k={s.k} "
                f"P@k={s.precision_at_k:.4f} R@k={s.recall_at_k:.4f} "
                f"Hit@k={s.hit_at_k:.4f} MRR={s.mrr:.4f} nDCG@k={s.ndcg_at_k:.4f} "
                f"p50={s.p50_latency_ms:.1f}ms p95={s.p95_latency_ms:.1f}ms"
            )
            if s.miss_counts:
                print(f"Miss breakdown: {s.miss_counts}")

        passed, failures = evaluate_gate(
            result.summary.mrr,
            result.summary.recall_at_k,
            args.fail_under_mrr,
            args.fail_under_recall,
        )
        if not passed:
            for msg in failures:
                print(f"GATE FAILED: {msg}", file=sys.stderr)
            return 1
        return 0

    parser.print_help(file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
