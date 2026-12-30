"""Environment configuration for vecprobe-mcp."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _parse_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class VecProbeConfig:
    """Runtime configuration loaded from environment variables."""

    dsn: str | None = None
    statement_timeout_ms: int = 5000
    embedding_provider: str = "none"  # "none" | "ollama" | "openai"
    embedding_model: str | None = None
    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    db_path: str = ".vecprobe/runs.db"
    max_chars: int = 20_000
    mask_pii: bool = False
    api_token: str | None = None
    allowed_origins: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_env(cls) -> VecProbeConfig:
        provider = os.getenv("VECPROBE_EMBEDDING_PROVIDER", "none").strip().lower()
        if provider not in {"none", "ollama", "openai"}:
            raise ValueError(
                f"Invalid VECPROBE_EMBEDDING_PROVIDER={provider!r}. "
                "Expected 'none', 'ollama', or 'openai'."
            )
        return cls(
            dsn=os.getenv("VECPROBE_DSN") or None,
            statement_timeout_ms=max(100, _parse_int(os.getenv("VECPROBE_STATEMENT_TIMEOUT_MS"), 5000)),
            embedding_provider=provider,
            embedding_model=os.getenv("VECPROBE_EMBEDDING_MODEL") or None,
            embedding_api_key=os.getenv("VECPROBE_EMBEDDING_API_KEY") or None,
            embedding_base_url=os.getenv("VECPROBE_EMBEDDING_BASE_URL") or None,
            db_path=os.getenv("VECPROBE_DB_PATH", ".vecprobe/runs.db"),
            max_chars=max(500, _parse_int(os.getenv("VECPROBE_MAX_CHARS"), 20_000)),
            mask_pii=_parse_bool(os.getenv("VECPROBE_MASK_PII"), False),
            api_token=os.getenv("VECPROBE_API_TOKEN") or None,
            allowed_origins=_parse_csv(os.getenv("VECPROBE_ALLOWED_ORIGINS")),
        )
