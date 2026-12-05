import json
import socket
from functools import wraps
from types import SimpleNamespace

import pytest
from haystack import Document, component
from haystack.core.errors import PipelineRuntimeError
from haystack.document_stores.in_memory import InMemoryDocumentStore
from pydantic import ValidationError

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


@component
class ThreeDimensionalEmbedder:
    def __init__(self, model: str):
        assert model == "fixture-model"

    @component.output_types(embedding=list[float])
    def run(self, text: str):
        return {"embedding": [1.0, 0.0, 0.0] if text == "question" else [1.0, 0.0]}


@pytest.fixture
def persisted_query_files(tmp_path, monkeypatch):
    def deny_network(*args, **kwargs):
        pytest.fail("query test attempted network access")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    store = InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False)
    store.write_documents(
        [
            Document(
                id=key,
                content=key,
                embedding=vector,
                meta={"document_id": source, "page": page, "page_end": page + 1},
            )
            for key, source, page, vector in [
                ("same", "source-a", 4, [1.0, 0.0, 0.0]),
                ("orthogonal", "source-b", 7, [0.0, 1.0, 0.0]),
                ("opposite", "source-c", 10, [-1.0, 0.0, 0.0]),
            ]
        ]
    )
    document_path = tmp_path / "store.json"
    manifest_path = tmp_path / "manifest.json"
    store.save_to_disk(str(document_path))
    manifest_path.write_text(
        json.dumps(
            {
                "index_dir": str(tmp_path),
                "store_path": str(document_path),
                "duplicate_policy": "overwrite",
                "rebuild": True,
                "source_identity": {
                    "chunks_sha256": "chunks",
                    "embeddings_sha256": "embeddings",
                    "embedding_model": "fixture-model",
                    "embedding_dimension": 3,
                    "ingest_parameters": {
                        "tokenizer": "test",
                        "chunk_size": 600,
                        "chunk_overlap": 90,
                        "strategy": "sections",
                        "min_chunk_tokens": 0,
                        "skip_patterns": [],
                        "box_pattern": None,
                    },
                },
                "documents_written": 3,
                "documents_in_store": 3,
            }
        ),
        encoding="utf-8",
    )
    return document_path, manifest_path


def test_persisted_query_passes_limit_and_preserves_all_hits(persisted_query_files, monkeypatch):
    monkeypatch.setattr(query, "OpenAITextEmbedder", ThreeDimensionalEmbedder)
    pipeline = query.build_query_pipeline(*persisted_query_files)
    retriever = pipeline.get_component("retriever")
    original_run = retriever.run
    requested_limits = []

    @wraps(original_run)
    def tracked_run(*args, **kwargs):
        requested_limits.append(kwargs["top_k"])
        return original_run(*args, **kwargs)

    monkeypatch.setattr(retriever, "run", tracked_run)
    result = run_query(pipeline, "question", 5)

    assert requested_limits == [5]
    assert [doc.id for doc in result["documents"]] == ["same", "orthogonal", "opposite"]
    assert [doc.score for doc in result["documents"]] == pytest.approx([1.0, 0.0, -1.0])
    trace = json.loads(json.dumps(result["trace"]))
    assert trace["top_k"] == 5
    assert trace["embedding_model"] == "fixture-model"
    assert [
        (hit["rank"], hit["chunk_id"], hit["document_id"], hit["page"], hit["page_end"])
        for hit in trace["hits"]
    ] == [
        (1, "same", "source-a", 4, 5),
        (2, "orthogonal", "source-b", 7, 8),
        (3, "opposite", "source-c", 10, 11),
    ]
    assert [hit["score"] for hit in trace["hits"]] == pytest.approx([1.0, 0.0, -1.0])


def test_invalid_query_vector_never_reaches_retriever(persisted_query_files, monkeypatch):
    monkeypatch.setattr(query, "OpenAITextEmbedder", ThreeDimensionalEmbedder)
    pipeline = query.build_query_pipeline(*persisted_query_files)
    retriever = pipeline.get_component("retriever")

    def deny_retrieval(*args, **kwargs):
        pytest.fail("retriever must not run for an invalid query vector")

    monkeypatch.setattr(retriever, "run", deny_retrieval)
    with pytest.raises(PipelineRuntimeError) as error:
        run_query(pipeline, "wrong dimension", 1)
    assert isinstance(error.value.__cause__, ValueError)
    assert str(error.value.__cause__) == "Query embedding dimension mismatch: expected 3, got 2"


@pytest.mark.parametrize("invalid_input", ["missing_store", "missing_manifest", "invalid_manifest"])
def test_invalid_files_fail_before_pipeline_setup(
    persisted_query_files, monkeypatch, invalid_input
):
    document_path, manifest_path = persisted_query_files
    if invalid_input == "missing_store":
        document_path.unlink()
    elif invalid_input == "missing_manifest":
        manifest_path.unlink()
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["source_identity"]["embedding_dimension"] = 0
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def deny_embedder(*args, **kwargs):
        pytest.fail("embedder must not be constructed when setup files are invalid")

    monkeypatch.setattr(query, "OpenAITextEmbedder", deny_embedder)
    expected_error = ValidationError if invalid_input == "invalid_manifest" else FileNotFoundError
    with pytest.raises(expected_error):
        query.build_query_pipeline(document_path, manifest_path)


@pytest.mark.parametrize(
    ("scores", "threshold", "decision"),
    [
        ([], None, "empty"),
        ([], 0.5, "empty"),
        ([0.4, 0.2], 0.5, "below_threshold"),
        ([0.5, 0.2], 0.5, "pass"),
        ([0.8, 0.2], 0.5, "pass"),
        ([-0.8, -0.9], None, "pass"),
    ],
)
def test_evidence_gate_decision(scores, threshold, decision):
    documents = [Document(id=str(i), score=score) for i, score in enumerate(scores)]
    original_documents = tuple(documents)
    snapshots = [doc.to_dict() for doc in documents]
    trace = {"retrieval": {"top_k": 2}, "evidence_gate": {"old": True}}
    original_trace = json.loads(json.dumps(trace))

    answer, updated_trace = query.apply_evidence_gate(documents, trace, min_best_score=threshold)

    assert updated_trace is not trace
    assert trace == original_trace
    assert json.loads(json.dumps(updated_trace)) == {
        "retrieval": {"top_k": 2},
        "evidence_gate": {
            "min_best_score": threshold,
            "best_score": scores[0] if scores else None,
            "decision": decision,
        },
    }
    assert [doc.to_dict() for doc in documents] == snapshots
    assert all(actual is original for actual, original in zip(documents, original_documents))
    if decision == "pass":
        assert answer is None
    else:
        assert answer is not None
        assert answer.answer == (
            "I don't have enough evidence in the retrieved documents to answer this question."
        )
        assert answer.insufficient_evidence is True
        assert answer.citations == []
        assert answer.retrieved_chunk_ids == [str(i) for i in range(len(scores))]


@pytest.mark.parametrize("score", [None, "0.8"])
@pytest.mark.parametrize("threshold", [None, 0.5])
def test_evidence_gate_rejects_invalid_best_score(score, threshold):
    document = Document(id="top", score=score)
    with pytest.raises(ValueError) as exc:
        query.apply_evidence_gate([document], {}, min_best_score=threshold)
    assert str(exc.value).startswith("Evidence-gate documents must have retrieval scores")
