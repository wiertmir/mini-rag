import json
import socket
import subprocess
import sys
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from haystack import DeserializationError, Document, component
from haystack.core.errors import PipelineRuntimeError
from haystack.dataclasses import ChatMessage
from haystack.document_stores.errors import DocumentStoreError
from haystack.document_stores.in_memory import InMemoryDocumentStore
from openai import AsyncOpenAI
from pydantic import ValidationError

from mini_rag.ask import InvalidCitationError
from mini_rag.haystack_pipeline import query
from mini_rag.haystack_pipeline.errors import InvalidDimensionError
from mini_rag.llm import OpenAIAnswerGenerator
from mini_rag.models import LlmAnswer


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
def evaluation_query_files(tmp_path):
    document_path = tmp_path / "store.json"
    manifest_path = tmp_path / "manifest.json"
    document_path.write_text("offline store fixture", encoding="utf-8")
    manifest_path.write_text("offline manifest fixture", encoding="utf-8")
    source_identity = SimpleNamespace(
        embedding_model="fixture-model",
        chunks_sha256="a" * 64,
        embeddings_sha256="b" * 64,
        ingest_parameters=SimpleNamespace(
            tokenizer="test",
            strategy="sections",
            chunk_size=600,
            chunk_overlap=90,
            min_chunk_tokens=0,
            skip_patterns=[],
            box_pattern=None,
        ),
    )
    data = SimpleNamespace(index_run_manifest=SimpleNamespace(source_identity=source_identity))
    return document_path, manifest_path, data


@pytest_asyncio.fixture
async def persisted_query_files(tmp_path, monkeypatch):
    def deny_network(*_args, **_kwargs):
        pytest.fail(f"query test attempted network access: {_args!r}, {_kwargs!r}")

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
                    "chunks_sha256": "a" * 64,
                    "embeddings_sha256": "b" * 64,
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

    def deny_retrieval(*_args, **_kwargs):
        pytest.fail(f"retriever must not run for an invalid query vector: {_args!r}, {_kwargs!r}")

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

    def deny_embedder(*_args, **_kwargs):
        pytest.fail(
            f"embedder must not be constructed for invalid setup files: {_args!r}, {_kwargs!r}"
        )

    monkeypatch.setattr(query, "OpenAITextEmbedder", deny_embedder)
    expected_error = ValidationError if invalid_input == "invalid_manifest" else FileNotFoundError
    with pytest.raises(expected_error):
        query.build_query_pipeline(document_path, manifest_path)


def test_committed_query_graph_reloads_in_clean_offline_process(persisted_query_files):
    document_path, manifest_path = persisted_query_files
    script = r"""
import asyncio
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import AsyncMock

for key in list(os.environ):
    if key.endswith("API_KEY"):
        os.environ.pop(key)
os.environ["HAYSTACK_TELEMETRY_ENABLED"] = "false"

def deny_network(*args, **kwargs):
    raise AssertionError("Saved query graph attempted network access")

from mini_rag.haystack_pipeline.query import load_query_pipeline
from mini_rag.haystack_pipeline.indexing import load_document_data


async def main():
    # Initialize asyncio before blocking the Windows loopback socketpair.
    socket.socket.connect = deny_network
    socket.socket.connect_ex = deny_network
    socket.create_connection = deny_network
    socket.getaddrinfo = deny_network

    data = load_document_data(Path(sys.argv[1]), Path(sys.argv[2]))
    pipeline = load_query_pipeline(Path("config/haystack-query.yaml"), data)
    embedder = pipeline.get_component("query_embedder")
    embedder.warm_up_async = AsyncMock()
    embedder.run_async = AsyncMock(return_value={"embedding": [1.0, 0.0, 0.0]})

    retriever = pipeline.get_component("retriever")
    validator = pipeline.get_component("validator")
    tracer = pipeline.get_component("tracer")
    identity = data.index_run_manifest.source_identity
    assert retriever.document_store is data.store
    assert retriever.scale_score is False
    assert embedder.model == identity.embedding_model
    assert validator.expected_dimension == identity.embedding_dimension
    assert tracer.source_identity == identity

    result = await pipeline.run_async(
        data={
            "query_embedder": {"text": "offline question"},
            "tracer": {"question": "offline question", "top_k": 5},
            "retriever": {"top_k": 5},
        }
    )
    assert [doc.id for doc in result["tracer"]["documents"]] == [
        "same",
        "orthogonal",
        "opposite",
    ]
    assert all(
        abs(actual - expected) < 1e-9
        for actual, expected in zip(
            [doc.score for doc in result["tracer"]["documents"]],
            [1.0, 0.0, -1.0],
            strict=True,
        )
    )
    assert all(
        abs(actual - expected) < 1e-9
        for actual, expected in zip(
            [hit["score"] for hit in result["tracer"]["trace"]["hits"]],
            [1.0, 0.0, -1.0],
            strict=True,
        )
    )
    print("saved query graph reload passed")


asyncio.run(main())
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(document_path), str(manifest_path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "saved query graph reload passed" in result.stdout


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


@pytest_asyncio.fixture
async def ranked_pipeline(monkeypatch):
    def deny_network(*_args, **_kwargs):
        pytest.fail(f"query test attempted network access: {_args!r}, {_kwargs!r}")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    store = InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False)
    documents = [
        Document(
            id=f"{key}_p{page:03d}_c001",
            content=f"Text {key}.",
            embedding=vector,
            meta={
                "document_id": key,
                "title": f"Title {key}",
                "collection": "fixture",
                "source_path": f"{key}.pdf",
                "source_url": f"https://example.invalid/{key}.pdf",
                "page": page,
                "page_end": page_end,
                "token_count": 3,
            },
        )
        for key, page, page_end, vector in [
            ("c", 10, 10, [-1.0, 0.0, 0.0]),
            ("a", 4, 5, [1.0, 0.0, 0.0]),
            ("b", 7, 7, [0.0, 1.0, 0.0]),
        ]
    ]
    store.write_documents(documents)
    identity = SimpleNamespace(embedding_model="fixture-model", embedding_dimension=3)
    manifest = SimpleNamespace(source_identity=identity)
    monkeypatch.setattr(
        query, "load_document_data", lambda *_: SimpleNamespace(unpack=lambda: (store, manifest))
    )
    monkeypatch.setattr(query, "OpenAITextEmbedder", ThreeDimensionalEmbedder)
    return query.build_query_pipeline(), store, documents


class FakeGenerator:
    def __init__(self, *texts: str):
        self.run_async = AsyncMock(
            return_value={"replies": [ChatMessage.from_assistant(text) for text in texts]}
        )

    def run(
        self,
        messages: list[ChatMessage],
        *,
        generation_kwargs: dict[str, object] | None = None,
    ) -> dict[str, list[ChatMessage]]:
        _ = messages, generation_kwargs
        raise AssertionError("FakeGenerator only supports async generation")


def fake_generator(*texts: str) -> FakeGenerator:
    return FakeGenerator(*texts)


def install_network_guard(monkeypatch):
    def deny_network(*args, **kwargs):
        pytest.fail(f"async query test attempted network access: {args!r}, {kwargs!r}")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)


async def test_generation_preserves_week_one_prompt_and_resolves_ranked_citations(
    ranked_pipeline, monkeypatch
):
    pipeline, _, _ = ranked_pipeline
    run = AsyncMock(wraps=pipeline.run_async)
    pipeline.run_async = run
    reply = LlmAnswer(answer="Fact [1]. Again [1].", cited_refs=[1], insufficient_evidence=False)
    generator = fake_generator(reply.model_dump_json())

    answer, trace = await query.run_haystack_query_async(pipeline, generator, "question", top_k=3)

    run.assert_awaited_once_with(
        data={
            "query_embedder": {"text": "question"},
            "tracer": {"question": "question", "top_k": 3},
            "retriever": {"top_k": 3},
        }
    )
    generator.run_async.assert_awaited_once()
    assert generator.run_async.await_args is not None
    messages = generator.run_async.await_args.args[0]
    assert generator.run_async.await_args.kwargs == {
        "generation_kwargs": {"response_format": LlmAnswer}
    }
    assert [message.role.value for message in messages] == ["system", "user"]
    assert isinstance(trace["answer"], dict)
    assert trace["answer"] == answer.model_dump(mode="json")
    assert trace["raw_reply"] == reply.model_dump_json()
    assert trace["prompt_chars"] == len(messages[1].text)
    assert set(trace["timings_s"]) == {"retrieval", "generation"}
    assert all(value >= 0.0 for value in trace["timings_s"].values())

    # Snapshot of the rendered Week 1 template, including its delimiters and blank lines.
    context = (
        "\n-------------------------------------------------------------------------------\n"
        "[1] Title a (a), pages 4-5\nText a.\n\n"
        "\n-------------------------------------------------------------------------------\n"
        "[2] Title b (b), page 7\nText b.\n\n"
        "\n-------------------------------------------------------------------------------\n"
        "[3] Title c (c), page 10\nText c.\n\n"
    )
    expected_prompt = (
        "\nUser question is below (wrapped by tripple ```)\n```\nquestion\n```\n\n"
        "Data fragments, your all knowledge base is below (wrapped by tripple ```):\n"
        f"```\n{context}\n```\n"
    )
    parse = AsyncMock(return_value=SimpleNamespace(usage=None, id="fixture", output_parsed=reply))
    async with AsyncOpenAI(api_key="fixture") as client:
        monkeypatch.setattr(client.responses, "parse", parse)
        await OpenAIAnswerGenerator(client, "fixture").generate_async("question", (context, {}))
    assert parse.await_args is not None
    week_one = parse.await_args.kwargs["input"]
    assert [message.text for message in messages] == [item["content"] for item in week_one]
    assert messages[1].text == expected_prompt == week_one[1]["content"]
    assert trace["evidence_gate"]["decision"] == "pass"
    assert answer.answer == reply.answer
    assert answer.retrieved_chunk_ids == ["a_p004_c001", "b_p007_c001", "c_p010_c001"]
    assert [citation.model_dump() for citation in answer.citations] == [
        {"ref": 1, "chunk_id": "a_p004_c001", "document_id": "a", "page": 4, "page_end": 5}
    ]


@pytest.mark.parametrize("decision", ["empty", "below_threshold"])
async def test_generation_is_skipped_when_evidence_fails(ranked_pipeline, monkeypatch, decision):
    pipeline, store, documents = ranked_pipeline
    if decision == "empty":
        store.delete_documents([doc.id for doc in documents])
    else:
        store.delete_documents(["a_p004_c001"])

    def deny_context(*_args):
        pytest.fail(f"context must not be built when evidence fails: {_args!r}")

    monkeypatch.setattr(query, "build_context", deny_context)
    generator = fake_generator()
    answer, trace = await query.run_haystack_query_async(
        pipeline, generator, "question", top_k=3, min_best_score=0.5
    )
    generator.run_async.assert_not_awaited()
    assert trace["evidence_gate"]["decision"] == decision
    assert isinstance(trace["answer"], dict)
    assert trace["answer"] == answer.model_dump(mode="json")
    assert trace["prompt_chars"] is None
    assert trace["raw_reply"] is None
    assert set(trace["timings_s"]) == {"retrieval"}
    assert trace["timings_s"]["retrieval"] >= 0.0
    assert answer.insufficient_evidence and not answer.citations
    assert answer.retrieved_chunk_ids == (
        [] if decision == "empty" else ["b_p007_c001", "c_p010_c001"]
    )


@pytest.mark.parametrize(("refuses", "refs"), [(True, []), (True, [1]), (False, [2])])
async def test_generation_uses_week_one_citation_diagnostics(
    ranked_pipeline, monkeypatch, refuses, refs
):
    pipeline, _, _ = ranked_pipeline
    logger = Mock()
    monkeypatch.setattr(query, "logger", logger)
    reply = LlmAnswer(
        answer="Not enough evidence." if refuses else "Fact [1].",
        cited_refs=refs,
        insufficient_evidence=refuses,
    )
    generator = fake_generator(reply.model_dump_json())
    answer, trace = await query.run_haystack_query_async(pipeline, generator, "question", top_k=3)
    generator.run_async.assert_awaited_once()
    assert generator.run_async.await_args is not None
    assert trace["evidence_gate"]["decision"] == "pass"
    assert answer.insufficient_evidence is refuses
    assert answer.retrieved_chunk_ids == ["a_p004_c001", "b_p007_c001", "c_p010_c001"]
    if refuses:
        assert answer.citations == []
        assert logger.error.call_count == int(bool(refs))
    else:
        assert [citation.ref for citation in answer.citations] == [1]
        assert [call.args[-1] for call in logger.warning.call_args_list] == [[1], [2]]


@pytest.mark.parametrize("texts", [(), ("{}", "{}"), ("",), (None,)])
async def test_generation_requires_exactly_one_nonempty_reply(ranked_pipeline, texts):
    pipeline, _, _ = ranked_pipeline
    generator = fake_generator(*texts)
    with pytest.raises(
        ValueError, match="^Haystack generator must return exactly one non-empty reply$"
    ):
        await query.run_haystack_query_async(pipeline, generator, "question", top_k=3)
    generator.run_async.assert_awaited_once()
    assert generator.run_async.await_args is not None


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("bad json", ValidationError),
        ("{}", ValidationError),
        ("   ", ValidationError),
        (
            '{"answer":"Fact [4].","cited_refs":[4],"insufficient_evidence":false}',
            InvalidCitationError,
        ),
        ('{"answer":"Fact.","cited_refs":[],"insufficient_evidence":false}', ValidationError),
    ],
)
async def test_generation_propagates_invalid_reply_errors(ranked_pipeline, text, error):
    pipeline, _, _ = ranked_pipeline
    generator = fake_generator(text)
    with pytest.raises(error):
        await query.run_haystack_query_async(pipeline, generator, "question", top_k=3)
    generator.run_async.assert_awaited_once()
    assert generator.run_async.await_args is not None


@pytest.mark.parametrize(
    ("field", "value"), [("score", None), ("score", 2.0), ("content", None), ("content", "")]
)
async def test_conversion_rejects_invalid_documents_with_pydantic(ranked_pipeline, field, value):
    _, _, documents = ranked_pipeline
    document = Document.from_dict({**documents[0].to_dict(), "score": 0.1, field: value})
    with pytest.raises(ValidationError):
        query.documents_to_search_results([document])


@pytest.mark.asyncio
async def test_evaluate_haystack_reuses_one_persisted_pipeline(
    ranked_pipeline, monkeypatch, tmp_path
):
    from mini_rag.hashing import calculate_file_sha, calculate_text_sha
    from mini_rag.haystack_pipeline import evaluation
    from mini_rag.models import (
        AnswerEvaluationRecord,
        AnswerEvaluationSummary,
        Question,
        QuestionType,
        ReviewStatusType,
    )
    from mini_rag.prompts import SYSTEM_PROMPT

    _, store, _ = ranked_pipeline
    document_path = tmp_path / "store.json"
    manifest_path = tmp_path / "manifest.json"
    questions_path = tmp_path / "questions.jsonl"
    output_dir = tmp_path / "results"
    store.save_to_disk(str(document_path))
    ingest = {
        "tokenizer": "test",
        "strategy": "sections",
        "chunk_size": 600,
        "chunk_overlap": 90,
        "min_chunk_tokens": 0,
        "skip_patterns": [],
        "box_pattern": None,
    }
    manifest_path.write_text(
        json.dumps(
            {
                "index_dir": str(tmp_path),
                "store_path": str(document_path),
                "duplicate_policy": "overwrite",
                "rebuild": True,
                "documents_written": 3,
                "documents_in_store": 3,
                "source_identity": {
                    "chunks_sha256": "a" * 64,
                    "embeddings_sha256": "b" * 64,
                    "embedding_model": "fixture-model",
                    "embedding_dimension": 3,
                    "ingest_parameters": ingest,
                },
            }
        ),
        encoding="utf-8",
    )
    questions = [
        Question(
            id=f"Q{i}",
            question=f"question {i}",
            type=QuestionType.SIMPLE,
            reference_answer="Fact.",
            expected_documents=["a"],
            answerable=True,
            review_status=ReviewStatusType.DRAFT_NOT_PAGE_VERIFIED,
        )
        for i in range(3)
    ]
    questions_path.write_text("\n".join(q.model_dump_json() for q in questions), encoding="utf-8")
    generator = fake_generator()
    generator.run_async.side_effect = [
        {"replies": [ChatMessage.from_assistant(reply.model_dump_json())]}
        for reply in (
            LlmAnswer(answer="Fact [1].", cited_refs=[1], insufficient_evidence=False),
            LlmAnswer(answer="Not enough evidence.", cited_refs=[], insufficient_evidence=True),
            LlmAnswer(answer="Invalid [99].", cited_refs=[99], insufficient_evidence=False),
        )
    ]
    load = Mock(wraps=evaluation.load_document_data)
    build = Mock(wraps=evaluation.build_query_pipeline_from_data)
    answer = AsyncMock(wraps=query.run_haystack_query_async)

    @component
    class EvaluationEmbedder:
        def __init__(self, model: str):
            assert model == "fixture-model"

        @component.output_types(embedding=list[float])
        def run(self, text: str):
            assert text in {q.question for q in questions}
            return {"embedding": [1.0, 0.0, 0.0]}

    monkeypatch.setattr(query, "OpenAITextEmbedder", EvaluationEmbedder)
    monkeypatch.setattr(evaluation, "load_document_data", load)
    monkeypatch.setattr(evaluation, "build_query_pipeline_from_data", build)
    monkeypatch.setattr(evaluation, "run_haystack_query_async", answer)

    await evaluation.evaluate_haystack_async(
        questions_path,
        output_dir,
        generator,
        "fixture-answer",
        document_path=document_path,
        manifest_path=manifest_path,
        top_k=2,
        min_best_score=0.8,
    )

    load.assert_called_once()
    build.assert_called_once()
    generator.run_async.assert_awaited()
    assert generator.run_async.await_count == 3
    assert len({id(call.args[0]) for call in answer.await_args_list}) == 1
    assert [call.args[2] for call in answer.await_args_list] == [q.question for q in questions]
    assert all(
        call.kwargs == {"top_k": 2, "min_best_score": 0.8} for call in answer.await_args_list
    )
    records = [
        AnswerEvaluationRecord.model_validate_json(line)
        for line in (output_dir / "baseline.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record.id for record in records] == [q.id for q in questions]
    assert [record.question for record in records] == [q.question for q in questions]
    assert records[0].cites_expected_document is True
    assert records[1].insufficient_evidence is True
    assert records[2].error == "invalid_citation"
    summary = AnswerEvaluationSummary.model_validate_json(
        (output_dir / "baseline_summary.json").read_text(encoding="utf-8")
    )
    assert summary.counts.model_dump() == {
        "records": 3,
        "errors": 1,
        "refusals": 1,
        "invalid_citation": 1,
        "answerable": 3,
        "answerable_citation_hits": 1,
    }
    assert summary.configuration.model_dump(exclude={"timestamp", "concurrency"}) == {
        "answer_model": "fixture-answer",
        "top_k": 2,
        "embedding_model": "fixture-model",
        "chunks_sha256": "a" * 64,
        "dataset_sha256": calculate_file_sha(questions_path),
        "prompt_sha256": calculate_text_sha(SYSTEM_PROMPT),
        "ingest_parameters": ingest,
    }
    assert summary.haystack is not None
    assert summary.haystack.model_dump() == {
        "backend": "haystack",
        "haystack_version": version("haystack-ai"),
        "embeddings_sha256": "b" * 64,
        "store_sha256": calculate_file_sha(document_path),
        "min_best_score": 0.8,
    }


async def test_duplicate_traced_question_error_names_duplicate_ids(
    evaluation_query_files, monkeypatch, tmp_path
):
    from mini_rag.haystack_pipeline import evaluation
    from mini_rag.models import Question, QuestionType, ReviewStatusType

    install_network_guard(monkeypatch)
    document_path, manifest_path, data = evaluation_query_files
    questions_path = tmp_path / "questions.jsonl"
    output_dir = tmp_path / "results"
    trace_path = tmp_path / "traces" / "q02.json"
    questions = [
        Question(
            id=question_id,
            question="Repeated question text",
            type=QuestionType.SIMPLE,
            reference_answer="Fact.",
            expected_documents=["a"],
            answerable=True,
            review_status=ReviewStatusType.DRAFT_NOT_PAGE_VERIFIED,
        )
        for question_id in ("Q02", "Q07")
    ]
    questions_path.write_text(
        "\n".join(question.model_dump_json() for question in questions), encoding="utf-8"
    )
    monkeypatch.setattr(evaluation, "build_query_pipeline_from_data", Mock(return_value=object()))
    monkeypatch.setattr(evaluation, "load_document_data", Mock(return_value=data))

    with pytest.raises(ValueError) as error:
        await evaluation.evaluate_haystack_async(
            questions_path,
            output_dir,
            fake_generator(),
            "fixture-answer",
            document_path=document_path,
            manifest_path=manifest_path,
            trace_path=trace_path,
        )

    assert "Q02" in str(error.value)
    assert "Q07" in str(error.value)
    assert not output_dir.exists()
    assert not trace_path.exists()


async def test_haystack_rejects_duplicate_non_traced_id_before_query_or_file_changes(
    evaluation_query_files, monkeypatch, tmp_path
):
    from unittest.mock import AsyncMock, Mock

    from mini_rag.haystack_pipeline import evaluation
    from mini_rag.models import Question, QuestionType, ReviewStatusType

    install_network_guard(monkeypatch)
    document_path, manifest_path, data = evaluation_query_files
    questions_path = tmp_path / "questions.jsonl"
    output_dir = tmp_path / "results"
    trace_path = tmp_path / "traces" / "q02.json"
    questions = [
        Question(
            id=question_id,
            question=question_text,
            type=QuestionType.SIMPLE,
            reference_answer="Fact.",
            expected_documents=["a"],
            answerable=True,
            review_status=ReviewStatusType.DRAFT_NOT_PAGE_VERIFIED,
        )
        for question_id, question_text in (
            ("Q01", "First unique text"),
            ("Q02", "Traced question"),
            ("Q01", "Repeated final ID"),
        )
    ]
    questions_path.write_text(
        "".join(question.model_dump_json() + "\n" for question in questions),
        encoding="utf-8",
    )
    output_dir.mkdir()
    existing_files = {
        "baseline.jsonl": b"old records\n",
        "baseline_summary.json": b"old summary\n",
    }
    for name, content in existing_files.items():
        (output_dir / name).write_bytes(content)
    trace_path.parent.mkdir()
    trace_path.write_bytes(b"old trace\n")

    monkeypatch.setattr(evaluation, "build_query_pipeline_from_data", Mock(return_value=object()))
    monkeypatch.setattr(evaluation, "load_document_data", Mock(return_value=data))
    query = AsyncMock()
    monkeypatch.setattr(evaluation, "run_haystack_query_async", query)

    with pytest.raises(ValueError, match="Q01"):
        await evaluation.evaluate_haystack_async(
            questions_path,
            output_dir,
            fake_generator(),
            "fixture-answer",
            document_path=document_path,
            manifest_path=manifest_path,
            force_overwrite=True,
            trace_path=trace_path,
        )

    query.assert_not_awaited()
    assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == existing_files
    assert trace_path.read_bytes() == b"old trace\n"


@pytest.mark.parametrize(
    ("invalid_input", "expected_error"),
    [
        ("missing_store", FileNotFoundError),
        ("invalid_store", DocumentStoreError),
        ("missing_manifest", FileNotFoundError),
        ("invalid_manifest", ValidationError),
        ("missing_graph", FileNotFoundError),
        ("invalid_graph", DeserializationError),
    ],
)
async def test_evaluator_invalid_setup_fails_before_writing_results(
    persisted_query_files, monkeypatch, tmp_path, invalid_input, expected_error
):
    from mini_rag.haystack_pipeline import evaluation
    from mini_rag.models import Question, QuestionType, ReviewStatusType

    document_path, manifest_path = persisted_query_files
    graph_path = tmp_path / "graph.yaml"
    graph_path.write_text(
        Path("config/haystack-query.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    questions_path = tmp_path / "questions.jsonl"
    question = Question(
        id="Q02",
        question="Which source is being traced?",
        type=QuestionType.SIMPLE,
        reference_answer="The source.",
        expected_documents=["source-a"],
        answerable=True,
        review_status=ReviewStatusType.DRAFT_NOT_PAGE_VERIFIED,
    )
    questions_path.write_text(question.model_dump_json(), encoding="utf-8")
    output_dir = tmp_path / "results"
    trace_path = tmp_path / "trace" / "q02.json"

    if invalid_input == "missing_store":
        document_path.unlink()
    elif invalid_input == "invalid_store":
        document_path.write_text("not JSON", encoding="utf-8")
    elif invalid_input == "missing_manifest":
        manifest_path.unlink()
    elif invalid_input == "invalid_manifest":
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["source_identity"]["embedding_dimension"] = 0
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    elif invalid_input == "missing_graph":
        graph_path.unlink()
    else:
        graph_path.write_text(
            "components:\n  rogue:\n    type: os.system\n    init_parameters: {}\n"
            "connections: []\n",
            encoding="utf-8",
        )

    evaluate = AsyncMock()
    monkeypatch.setattr(evaluation, "evaluate_answers_async", evaluate)
    with pytest.raises(expected_error):
        await evaluation.evaluate_haystack_async(
            questions_path,
            output_dir,
            fake_generator(),
            "fixture-answer",
            document_path=document_path,
            manifest_path=manifest_path,
            pipeline_path=graph_path,
            trace_path=trace_path,
        )

    evaluate.assert_not_awaited()
    assert not output_dir.exists()
    assert not trace_path.exists()


async def test_q02_error_writes_error_record_but_no_trace(
    evaluation_query_files, monkeypatch, tmp_path
):
    from mini_rag.haystack_pipeline import evaluation
    from mini_rag.models import Question, QuestionType, ReviewStatusType

    install_network_guard(monkeypatch)
    document_path, manifest_path, data = evaluation_query_files
    question = Question(
        id="Q02",
        question="Which source is being traced?",
        type=QuestionType.SIMPLE,
        reference_answer="The source.",
        expected_documents=["source-a"],
        answerable=True,
        review_status=ReviewStatusType.DRAFT_NOT_PAGE_VERIFIED,
    )
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(question.model_dump_json(), encoding="utf-8")
    output_dir = tmp_path / "results"
    trace_path = tmp_path / "traces" / "q02.json"
    pipeline = object()
    generator = fake_generator()
    query = AsyncMock(side_effect=ValueError("invalid query response"))
    logger = Mock()
    monkeypatch.setattr(evaluation, "load_document_data", Mock(return_value=data))
    monkeypatch.setattr(evaluation, "build_query_pipeline_from_data", Mock(return_value=pipeline))
    monkeypatch.setattr(evaluation, "run_haystack_query_async", query)
    monkeypatch.setattr(evaluation, "logger", logger)

    await evaluation.evaluate_haystack_async(
        questions_path,
        output_dir,
        generator,
        "fixture-answer",
        document_path=document_path,
        manifest_path=manifest_path,
        trace_path=trace_path,
    )

    query.assert_awaited_once_with(
        pipeline, generator, question.question, top_k=5, min_best_score=None
    )
    records = [
        json.loads(line)
        for line in (output_dir / "baseline.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1
    assert records[0]["id"] == "Q02"
    assert records[0]["error"] == "ValueError"
    summary = json.loads((output_dir / "baseline_summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["records"] == 1
    assert summary["counts"]["errors"] == 1
    assert not trace_path.exists()
    logger.error.assert_called_once()
    assert "no trace" in logger.error.call_args.args[0].lower()
    assert "baseline.jsonl" in logger.error.call_args.args[0]
    assert "Q02" in logger.error.call_args.args


@pytest.mark.asyncio
async def test_q02_trace_is_saved_from_its_single_evaluation_query(
    evaluation_query_files, monkeypatch, tmp_path
):
    from mini_rag.haystack_pipeline import evaluation
    from mini_rag.models import Answer, Question, QuestionType, ReviewStatusType

    install_network_guard(monkeypatch)
    document_path, manifest_path, data = evaluation_query_files
    question_text = "Which source is being traced?"
    question = Question(
        id="Q02",
        question=question_text,
        type=QuestionType.SIMPLE,
        reference_answer="The source.",
        expected_documents=["source-a"],
        answerable=True,
        review_status=ReviewStatusType.DRAFT_NOT_PAGE_VERIFIED,
    )
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(question.model_dump_json(), encoding="utf-8")
    output_dir = tmp_path / "results"
    trace_path = tmp_path / "traces" / "q02.json"
    pipeline = object()
    generator = fake_generator()
    answer = Answer(
        answer="Not enough evidence.",
        citations=[],
        insufficient_evidence=True,
        retrieved_chunk_ids=[],
    )
    trace = {
        "question": question_text,
        "evidence_gate": {"decision": "empty"},
        "answer": answer.model_dump(mode="json"),
    }
    query = AsyncMock(return_value=(answer, trace))
    logger = Mock()
    monkeypatch.setattr(evaluation, "load_document_data", Mock(return_value=data))
    monkeypatch.setattr(evaluation, "build_query_pipeline_from_data", Mock(return_value=pipeline))
    monkeypatch.setattr(evaluation, "run_haystack_query_async", query)
    monkeypatch.setattr(evaluation, "logger", logger)

    await evaluation.evaluate_haystack_async(
        questions_path,
        output_dir,
        generator,
        "fixture-answer",
        document_path=document_path,
        manifest_path=manifest_path,
        trace_path=trace_path,
    )

    query.assert_awaited_once_with(pipeline, generator, question_text, top_k=5, min_best_score=None)
    saved_trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert saved_trace == trace
    assert saved_trace["answer"] == answer.model_dump(mode="json")
    assert trace_path.parent.is_dir()
    logger.info.assert_called_once()
    log_args = logger.info.call_args.args
    log_message = log_args[0].format(*log_args[1:])
    assert "Q02" in log_message
    assert str(trace_path) in log_message
    baseline_record = json.loads(
        (output_dir / "baseline.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert baseline_record["id"] == "Q02"
    assert baseline_record["answer"] == answer.answer
    assert baseline_record["citations"] == [
        citation.model_dump(mode="json") for citation in answer.citations
    ]
    assert baseline_record["insufficient_evidence"] == answer.insufficient_evidence
    assert baseline_record["retrieved_chunk_ids"] == answer.retrieved_chunk_ids
