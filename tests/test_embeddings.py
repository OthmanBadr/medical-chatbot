import json

import httpx

from medical_chatbot.knowledge import Embedder
from medical_chatbot.knowledge.embeddings import CachedEmbedder, ModelServerEmbedder
from medical_chatbot.llm.openai_compatible import OpenAICompatibleClient


class EmbeddingServer:
    """Fake /embeddings endpoint: vector = [len(text), call number]."""

    def __init__(self) -> None:
        self.inputs: list[list[str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        self.inputs.append(texts)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [float(len(text)), float(len(self.inputs))]}
                    for i, text in enumerate(texts)
                ]
            },
        )

    def embedder(self, **kwargs) -> ModelServerEmbedder:
        client = OpenAICompatibleClient("http://server/v1", transport=httpx.MockTransport(self))
        return ModelServerEmbedder(client, "qwen3-embedding:0.6b", **kwargs)


class CountingEmbedder:
    def __init__(self) -> None:
        self.document_calls: list[list[str]] = []

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [[float(len(text))] for text in texts]

    def embed_query(self, text):
        return [0.0]


def test_model_server_embedder_satisfies_the_protocol() -> None:
    assert isinstance(EmbeddingServer().embedder(), Embedder)


def test_documents_are_sent_in_batches_without_the_instruction() -> None:
    server = EmbeddingServer()

    vectors = server.embedder(batch_size=2, query_instruction="Q: ").embed_documents(
        ["a", "bb", "ccc"]
    )

    assert server.inputs == [["a", "bb"], ["ccc"]]
    assert [vector[0] for vector in vectors] == [1.0, 2.0, 3.0]


def test_queries_get_the_instruction_prefix() -> None:
    server = EmbeddingServer()

    server.embedder(query_instruction="Instruct: find\nQuery:").embed_query("headache")

    assert server.inputs == [["Instruct: find\nQuery:headache"]]


def test_cache_embeds_each_passage_only_once_across_restarts(tmp_path) -> None:
    inner = CountingEmbedder()
    path = tmp_path / "cache.json"

    first = CachedEmbedder(inner, path, namespace="m").embed_documents(["a", "bb"])
    second = CachedEmbedder(inner, path, namespace="m").embed_documents(["bb", "a", "ccc"])

    assert first == [[1.0], [2.0]]
    assert second == [[2.0], [1.0], [3.0]]
    assert inner.document_calls == [["a", "bb"], ["ccc"]]


def test_changing_the_model_namespace_re_embeds(tmp_path) -> None:
    inner = CountingEmbedder()
    path = tmp_path / "cache.json"

    CachedEmbedder(inner, path, namespace="model-a").embed_documents(["a"])
    CachedEmbedder(inner, path, namespace="model-b").embed_documents(["a"])

    assert inner.document_calls == [["a"], ["a"]]


def test_damaged_cache_file_is_rebuilt(tmp_path) -> None:
    path = tmp_path / "cache.json"
    path.write_text("{not json", encoding="utf-8")
    inner = CountingEmbedder()

    vectors = CachedEmbedder(inner, path, namespace="m").embed_documents(["a"])

    assert vectors == [[1.0]]
    assert json.loads(path.read_text(encoding="utf-8"))


def test_queries_are_never_cached(tmp_path) -> None:
    server = EmbeddingServer()
    cached = CachedEmbedder(server.embedder(), tmp_path / "cache.json", namespace="m")

    cached.embed_query("headache")
    cached.embed_query("headache")

    assert len(server.inputs) == 2
