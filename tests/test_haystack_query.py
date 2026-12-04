import json
from types import SimpleNamespace

import pytest
from haystack import Document, component
from haystack.core.errors import PipelineRuntimeError
from haystack.document_stores.in_memory import InMemoryDocumentStore

from mini_rag.haystack_pipeline import query
from mini_rag.haystack_pipeline.errors import InvalidDimensionError


@component
class FixedEmbedder:
    def __init__(self, model: str):
        assert model == "fixture-model"

    @component.output_types(embedding=list[float])
    def run(self, text: str):
        return {"embedding": [1.0, 0.0] if text == "question" else [1.0]}


@pytest.fixture
def pipeline(monkeypatch):
    store = InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False)
    store.write_documents(
        [
            Document(
                id=key,
                embedding=vector,
                meta={"document_id": "source", "page": 4, "page_end": 5},
            )
            for key, vector in [("opposite", [-1.0, 0.0]), ("same", [1.0, 0.0])]
        ]
    )
    identity = SimpleNamespace(embedding_model="fixture-model", embedding_dimension=2)
    manifest = SimpleNamespace(source_identity=identity)
    monkeypatch.setattr(
        query, "load_document_data", lambda *_: SimpleNamespace(unpack=lambda: (store, manifest))
    )
    monkeypatch.setattr(query, "OpenAITextEmbedder", FixedEmbedder)
    return query.build_query_pipeline()


def run_query(pipeline, question, top_k):
    return pipeline.run(
        {
            "query_embedder": {"text": question},
            "retriever": {"top_k": top_k},
            "tracer": {"question": question, "top_k": top_k},
        }
    )["tracer"]


@pytest.mark.parametrize(("top_k", "scores"), [(1, [1.0]), (3, [1.0, -1.0])])
def test_query_scores_limit_and_trace(pipeline, top_k, scores):
    result = run_query(pipeline, "question", top_k)
    assert [doc.score for doc in result["documents"]] == pytest.approx(scores)
    trace = json.loads(json.dumps(result["trace"]))
    assert trace["question"] == "question"
    assert trace["embedding_model"] == "fixture-model"
    assert trace["top_k"] == top_k
    assert trace["hits"][0] == {
        "rank": 1,
        "score": 1.0,
        "chunk_id": "same",
        "document_id": "source",
        "page": 4,
        "page_end": 5,
    }


def test_invalid_dimension_fails_in_validator(pipeline):
    with pytest.raises(PipelineRuntimeError) as error:
        run_query(pipeline, "wrong dimension", 1)
    assert isinstance(error.value.__cause__, InvalidDimensionError)
    assert "expected 2, got 1" in str(error.value.__cause__)


def test_pipeline_exposes_trace_as_a_connectable_output(pipeline):
    assert "trace" in pipeline.outputs()["tracer"]
