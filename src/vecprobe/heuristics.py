"""Pure-Python chunk quality heuristics and score-spread diagnostics."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

from vecprobe.models import DistanceMetric, ScoreDiagnostics

_TERMINAL_ENDINGS = (".", "!", "?", ":", '"', "'", ")", "]", "}", "`")
_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")


def distance_to_score(distance: float, metric: DistanceMetric) -> float:
    """Convert raw pgvector distance into a higher-is-better similarity score."""
    if metric == "cosine":
        # pgvector <=> returns cosine distance in [0, 2]
        return 1.0 - distance
    if metric == "ip":
        # pgvector <#> returns negative inner product
        return -distance
    # l2: <-> returns Euclidean distance >= 0; map smoothly to (0, 1]
    return 1.0 / (1.0 + max(0.0, distance))


def _has_orphaned_markdown_table(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    table_lines = [line for line in lines if _TABLE_ROW_RE.match(line)]
    if not table_lines:
        return False
    has_separator = any(_TABLE_SEP_RE.match(line) for line in lines)
    if len(table_lines) >= 2 and not has_separator:
        return True
    if _TABLE_ROW_RE.match(lines[0]) and not _TABLE_SEP_RE.match(lines[0]) and len(lines) > 1:
        if not _TABLE_SEP_RE.match(lines[1]):
            return True
    return False


def analyze_chunk_health(text: str, seen_hashes: set[str] | None = None) -> list[str]:
    """Return a list of chunk-boundary and content-quality flags."""
    flags: list[str] = []
    stripped = text.strip()

    if len(stripped) < 50:
        flags.append("too_short")

    if stripped:
        first = stripped[0]
        if first.islower() or first in ",;)]}":
            flags.append("mid_sentence_start")
        last = stripped[-1]
        if last not in _TERMINAL_ENDINGS and len(stripped) >= 50:
            flags.append("mid_sentence_end")

    if _has_orphaned_markdown_table(stripped):
        flags.append("orphaned_markdown_table")

    if seen_hashes is not None:
        digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            flags.append("duplicate_text")
        else:
            seen_hashes.add(digest)

    return flags


def analyze_score_spread(scores: Sequence[float], metric: DistanceMetric) -> ScoreDiagnostics:
    """Detect flat similarity curves and summarize score spread."""
    if not scores:
        return ScoreDiagnostics()

    top_score = max(scores)
    min_score = min(scores)
    mean_score = sum(scores) / len(scores)
    spread = top_score - min_score

    flat_curve = False
    warning: str | None = None
    if len(scores) >= 3:
        threshold = 0.03 if metric == "cosine" else 0.05
        if spread < threshold:
            flat_curve = True
            warning = (
                f"Flat score curve detected (spread={spread:.4f} < {threshold}). "
                "The embedding model may lack discrimination for this query or corpus."
            )

    return ScoreDiagnostics(
        top_score=round(top_score, 6),
        min_score=round(min_score, 6),
        mean_score=round(mean_score, 6),
        spread=round(spread, 6),
        flat_curve=flat_curve,
        warning=warning,
    )
