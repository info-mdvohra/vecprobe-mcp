"""Defense-in-depth safety utilities: SQL AST validation, PII masking, untrusted framing, truncation."""

from __future__ import annotations

import json
import re
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class UnsafeSQLError(ValueError):
    """Raised when user-supplied SQL fails read-only AST validation."""


_FORBIDDEN_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.TruncateTable,
    exp.Grant,
    exp.Command,
    exp.Set,
    exp.Merge,
    exp.Copy,
    exp.Lock,
)

# Extra AST class names that may vary across sqlglot versions.
_FORBIDDEN_NODE_NAMES = frozenset(
    {
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Alter",
        "Create",
        "TruncateTable",
        "Grant",
        "Revoke",
        "Copy",
        "Command",
        "Set",
        "Do",
        "Call",
        "Explain",
        "Lock",
        "Merge",
        "Transaction",
        "Commit",
        "Rollback",
        "Pragma",
    }
)

_DANGEROUS_FUNCTIONS = frozenset(
    {
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_stat_file",
        "lo_import",
        "lo_export",
        "lo_unlink",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "copy_to",
        "query_to_xml",
        "set_config",
    }
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
_API_KEY_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}\b"),
)


def _check_ast_readonly(expression: exp.Expression) -> None:
    for node in expression.walk():
        if isinstance(node, _FORBIDDEN_NODES) or type(node).__name__ in _FORBIDDEN_NODE_NAMES:
            raise UnsafeSQLError(f"Forbidden SQL operation detected: {type(node).__name__}")
        if isinstance(node, exp.Anonymous):
            fn_name = node.name.lower()
            if fn_name in _DANGEROUS_FUNCTIONS:
                raise UnsafeSQLError(f"Forbidden SQL function detected: {fn_name}")
        elif isinstance(node, exp.Func):
            fn_name = (node.sql_name() or "").lower()
            if fn_name in _DANGEROUS_FUNCTIONS:
                raise UnsafeSQLError(f"Forbidden SQL function detected: {fn_name}")


def validate_readonly_sql(sql: str) -> str:
    """Validate that *sql* is a single read-only SELECT/CTE query."""
    stripped = sql.strip()
    if not stripped:
        raise UnsafeSQLError("SQL query cannot be empty.")

    # Strip a single trailing semicolon so benign queries still pass.
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()
    if ";" in stripped:
        # Let sqlglot verify whether semicolon is inside a string literal or multi-statement.
        pass

    try:
        statements = sqlglot.parse(stripped, dialect="postgres")
    except ParseError as exc:
        raise UnsafeSQLError(f"Invalid SQL syntax: {exc}") from exc

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise UnsafeSQLError(
            f"Only a single read-only SQL statement is allowed (got {len(statements)})."
        )

    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union, exp.Subquery)):
        raise UnsafeSQLError(
            f"Only SELECT/WITH queries are allowed (got {type(stmt).__name__})."
        )

    _check_ast_readonly(stmt)
    return stripped


def validate_where_clause(where_clause: str) -> str:
    """Validate a SQL WHERE predicate fragment via sqlglot."""
    cleaned = where_clause.strip()
    if not cleaned:
        raise UnsafeSQLError("WHERE clause cannot be empty.")
    if cleaned.lower().startswith("where "):
        cleaned = cleaned[6:].strip()

    probe_sql = f"SELECT 1 FROM _vecprobe_table WHERE {cleaned}"
    validate_readonly_sql(probe_sql)
    return cleaned


def validate_identifier(name: str, allow_schema: bool = False) -> str:
    """Validate a SQL identifier (optionally schema.table)."""
    cleaned = name.strip()
    parts = cleaned.split(".") if allow_schema else [cleaned]
    if not parts or len(parts) > (2 if allow_schema else 1):
        raise UnsafeSQLError(f"Invalid SQL identifier: {name!r}")
    for part in parts:
        if not _IDENTIFIER_RE.match(part):
            raise UnsafeSQLError(f"Invalid SQL identifier: {name!r}")
    return cleaned


def quote_identifier(name: str, allow_schema: bool = False) -> str:
    """Validate and double-quote a Postgres identifier safely."""
    validated = validate_identifier(name, allow_schema=allow_schema)
    return ".".join(f'"{part}"' for part in validated.split("."))


def mask_pii(text: str) -> str:
    """Mask common PII and API key patterns in chunk text."""
    masked = _EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    for pattern in _API_KEY_PATTERNS:
        masked = pattern.sub("[SECRET_REDACTED]", masked)
    masked = _PHONE_RE.sub("[PHONE_REDACTED]", masked)
    return masked


def wrap_untrusted_chunk(text: str) -> str:
    """Wrap stored chunk text in explicit untrusted-data XML boundaries."""
    sanitized = text.replace("</untrusted_chunk_data>", "<\\/untrusted_chunk_data>")
    return f"<untrusted_chunk_data>\n{sanitized}\n</untrusted_chunk_data>"


def enforce_char_budget(payload: dict[str, Any], max_chars: int = 20_000) -> dict[str, Any]:
    """Ensure JSON-serialized tool output does not exceed *max_chars*.

    Truncates chunk/near_miss text fields proportionally first, then drops trailing
    items if needed, marking ``truncated=True`` and ``total_chars`` metadata.
    """
    serialized = json.dumps(payload, default=str)
    total_chars = len(serialized)
    if total_chars <= max_chars:
        result = dict(payload)
        if "total_chars" in result:
            result["total_chars"] = total_chars
        return result

    result = json.loads(serialized)
    result["truncated"] = True
    result["original_chars"] = total_chars

    # First pass: shrink content fields in chunks and near_misses.
    for list_key in ("chunks", "near_misses"):
        items = result.get(list_key)
        if isinstance(items, list) and items:
            per_item_limit = max(80, min(600, max_chars // (len(items) * 2)))
            for item in items:
                content = item.get("content")
                if isinstance(content, str) and len(content) > per_item_limit:
                    item["content"] = content[:per_item_limit] + " ...[truncated]"
                    if "<untrusted_chunk_data>" in content and "</untrusted_chunk_data>" not in item["content"]:
                        item["content"] += "\n</untrusted_chunk_data>"

    # Second pass: drop trailing near_misses, then trailing chunks if still too large.
    for list_key in ("near_misses", "chunks"):
        while len(json.dumps(result, default=str)) > max_chars and result.get(list_key):
            result[list_key].pop()

    # Final fallback for arbitrary payloads (e.g. huge raw_plan).
    if len(json.dumps(result, default=str)) > max_chars and "raw_plan" in result:
        result["raw_plan"] = {"truncated": True, "note": "Raw plan omitted to respect max_chars budget."}

    result["total_chars"] = len(json.dumps(result, default=str))
    return result
