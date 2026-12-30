import httpx
import pytest

from vecprobe.embedders import EmbedderError, NoneEmbedder, OllamaEmbedder, OpenAICompatibleEmbedder


async def test_none_embedder_raises():
    with pytest.raises(EmbedderError):
        await NoneEmbedder().embed(["hello"])


async def test_ollama_embedder_and_legacy_fallback():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        emb = OllamaEmbedder(model="nomic-embed-text", client=client)
        vecs = await emb.embed(["a", "b"])
        assert vecs == [[0.1, 0.2], [0.3, 0.4]]

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return httpx.Response(404)
        return httpx.Response(200, json={"embedding": [0.5, 0.6]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(legacy_handler)) as client:
        emb = OllamaEmbedder(model="nomic-embed-text", client=client)
        vecs = await emb.embed(["a"])
        assert vecs == [[0.5, 0.6]]


async def test_openai_compatible_embedder():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.3, 0.4]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        emb = OpenAICompatibleEmbedder(
            model="text-embedding-3-small",
            api_key="test-key",
            client=client,
        )
        vecs = await emb.embed(["first", "second"])
        assert vecs == [[0.1, 0.2], [0.3, 0.4]]
