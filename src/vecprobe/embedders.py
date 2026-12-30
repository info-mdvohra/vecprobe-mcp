"""Pluggable lightweight HTTP embedders (Ollama, OpenAI-compatible, none/passthrough)."""

from __future__ import annotations

from typing import Protocol

import httpx

from vecprobe.config import VecProbeConfig


class EmbedderError(RuntimeError):
    """Raised when an embedding request fails or is misconfigured."""


class Embedder(Protocol):
    """Minimal async embedding provider interface."""

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class NoneEmbedder:
    """Default embedder when only raw query_vector inputs are used."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise EmbedderError(
            "No embedding provider is configured (VECPROBE_EMBEDDING_PROVIDER=none). "
            "Pass query_vector directly or configure 'ollama' or 'openai'."
        )


class OllamaEmbedder:
    """Local/remote Ollama HTTP embedder (no extra SDK dependency)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client

    async def _post(self, path: str, payload: dict) -> httpx.Response:
        if self._client is not None:
            return await self._client.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            return await client.post(f"{self.base_url}{path}", json=payload)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self._post("/api/embed", {"model": self.model, "input": texts})
        if resp.status_code == 404:
            # Older Ollama versions expose /api/embeddings for single prompts.
            vectors: list[list[float]] = []
            for text in texts:
                legacy = await self._post("/api/embeddings", {"model": self.model, "prompt": text})
                if legacy.status_code >= 400:
                    raise EmbedderError(f"Ollama embedding failed ({legacy.status_code}): {legacy.text}")
                data = legacy.json()
                vectors.append([float(x) for x in data["embedding"]])
            return vectors
        if resp.status_code >= 400:
            raise EmbedderError(f"Ollama embedding failed ({resp.status_code}): {resp.text}")
        data = resp.json()
        return [[float(x) for x in vec] for vec in data["embeddings"]]


class OpenAICompatibleEmbedder:
    """OpenAI or OpenAI-compatible HTTP /embeddings client."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "input": texts}
        url = f"{self.base_url}/embeddings"

        if self._client is not None:
            resp = await self._client.post(url, json=payload, headers=headers, timeout=self.timeout)
        else:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, json=payload, headers=headers)

        if resp.status_code >= 400:
            raise EmbedderError(f"Embedding API failed ({resp.status_code}): {resp.text}")
        data = resp.json()
        items = sorted(data["data"], key=lambda item: item.get("index", 0))
        return [[float(x) for x in item["embedding"]] for item in items]


def build_embedder(config: VecProbeConfig) -> Embedder:
    """Construct the configured embedder from VecProbeConfig."""
    if config.embedding_provider == "none":
        return NoneEmbedder()
    if config.embedding_provider == "ollama":
        if not config.embedding_model:
            raise EmbedderError("VECPROBE_EMBEDDING_MODEL is required for provider 'ollama'.")
        return OllamaEmbedder(
            model=config.embedding_model,
            base_url=config.embedding_base_url or "http://127.0.0.1:11434",
        )
    if config.embedding_provider == "openai":
        if not config.embedding_model:
            raise EmbedderError("VECPROBE_EMBEDDING_MODEL is required for provider 'openai'.")
        return OpenAICompatibleEmbedder(
            model=config.embedding_model,
            api_key=config.embedding_api_key,
            base_url=config.embedding_base_url or "https://api.openai.com/v1",
        )
    raise EmbedderError(f"Unsupported embedding provider: {config.embedding_provider!r}")
