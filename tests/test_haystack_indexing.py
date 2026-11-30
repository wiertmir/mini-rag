"""Offline cached-index adapter contract for #86."""

import json
import socket
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio
from haystack import Document, Pipeline

from mini_rag.errors import DimensionMismatchError, IndexAndChunksNotSyncError, StaleIndexError
from mini_rag.hashing import calculate_file_sha
from mini_rag.haystack_pipeline.components import IndexLoader
from mini_rag.models import Chunk, EmbeddingManifest
from mini_rag.storage import save_index


@pytest_asyncio.fixture(autouse=True)
async def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Install after pytest creates the loop: Windows uses a loopback socketpair
    # to initialize its event loop. The component itself still cannot connect.
    monkeypatch.setenv("HAYSTACK_TELEMETRY_ENABLED", "false")
    monkeypatch.setenv("DD_TRACE_ENABLED", "false")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def deny_network(*args: object, **kwargs: object) -> None:
        pytest.fail("Cached index import attempted network access")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)


@pytest.fixture
def cached_index(tmp_path: Path) -> tuple[Path, Path, list[Chunk]]:
    # Deliberately non-sorted IDs, repeated text, distinct vectors and multi-page provenance.
    chunks = [
        Chunk(
            chunk_id=f"{doc}_p004_c001",
            document_id=doc,
            title=f"Title {doc}",
            collection="offline",
            source_path=Path("sources") / f"{doc}.pdf",
            source_url=f"https://example.test/{doc}.pdf",
            page=4,
            page_end=6,
            text="  Repeated text\nwith spacing  ",
            token_count=7,
        )
        for doc in ("z", "a")
    ]
    chunks_path = tmp_path / "chunks_fixture.jsonl"
    chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")
    ingest = {
        "parameters": {
            "tokenizer": "test",
            "chunk_size": 600,
            "chunk_overlap": 90,
            "strategy": "sections",
            "min_chunk_tokens": 0,
            "skip_patterns": [],
            "box_pattern": None,
        },
        "summary": {"documents": 2, "pages": 6, "chunks": 2, "errors": 0},
        "documents": [],
        "errors": [],
    }
    (tmp_path / "ingest_manifest_fixture.json").write_text(json.dumps(ingest), encoding="utf-8")
    index_dir = tmp_path / "index"
    save_index(
        index_dir,
        np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
        EmbeddingManifest(
            model="offline-fixture",
            dimension=3,
            records=2,
            chunks_path=chunks_path,
            chunks_sha256=calculate_file_sha(chunks_path),
        ),
    )
    return index_dir, chunks_path, chunks


def snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def assert_documents(documents: list[Document], chunks: list[Chunk]) -> None:
    assert len(documents) == 2
    for doc, chunk, row in zip(documents, chunks, ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), strict=True):
        assert doc.id == chunk.chunk_id
        assert doc.content == chunk.text
        assert doc.embedding == row
        assert doc.meta == chunk.model_dump(mode="json", exclude={"text"})
        assert isinstance(doc.meta["source_path"], str)
        assert Chunk.model_validate({**doc.meta, "text": doc.content}) == chunk
        # Document metadata is suitable for the later persistence card.
        json.dumps(doc.meta)


async def test_cached_loader_preserves_documents_and_source_files(
    cached_index: tuple[Path, Path, list[Chunk]], tmp_path: Path
) -> None:
    index_dir, _, chunks = cached_index
    before = snapshot(tmp_path)
    result = await IndexLoader(index_dir).run_async()
    assert set(result) == {"documents"}
    assert_documents(result["documents"], chunks)
    assert snapshot(tmp_path) == before


async def test_explicit_chunks_override_replaces_stale_manifest_path(
    cached_index: tuple[Path, Path, list[Chunk]],
) -> None:
    index_dir, chunks_path, chunks = cached_index
    path = index_dir / "embedding_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["chunks_path"] = str(chunks_path.parent / "missing.jsonl")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert_documents((await IndexLoader(index_dir, chunks_path).run_async())["documents"], chunks)


async def test_loader_exposes_documents_in_async_pipeline(
    cached_index: tuple[Path, Path, list[Chunk]],
) -> None:
    index_dir, _, chunks = cached_index
    pipeline = Pipeline()
    pipeline.add_component("loader", IndexLoader(index_dir))
    result = await pipeline.run_async({})
    assert_documents(result["loader"]["documents"], chunks)


@pytest.mark.parametrize("corruption", ["hash", "shape", "dtype", "rows", "missing_matrix"])
async def test_invalid_cache_raises_without_rewriting_or_network(
    cached_index: tuple[Path, Path, list[Chunk]], tmp_path: Path, corruption: str
) -> None:
    index_dir, chunks_path, _ = cached_index
    matrix_path = index_dir / "embeddings.npy"
    expected: type[Exception]
    if corruption == "hash":
        chunks_path.write_text(chunks_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        expected = StaleIndexError
    elif corruption == "shape":
        np.save(matrix_path, np.ones((2, 4), dtype=np.float32))
        expected = DimensionMismatchError
    elif corruption == "dtype":
        np.save(matrix_path, np.eye(2, 3, dtype=np.float64))
        expected = ValueError
    elif corruption == "rows":
        # Manifest and matrix agree, but there are still two source chunks.
        np.save(matrix_path, np.ones((1, 3), dtype=np.float32))
        manifest_path = index_dir / "embedding_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["records"] = 1
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        expected = IndexAndChunksNotSyncError
    else:
        matrix_path.unlink()
        expected = FileNotFoundError
    before = snapshot(tmp_path)
    with pytest.raises(expected):
        await IndexLoader(index_dir).run_async()
    assert snapshot(tmp_path) == before


@pytest.fixture
def writer_index(cached_index: tuple[Path, Path, list[Chunk]]) -> tuple[Path, list[Chunk]]:
    index_dir, chunks_path, chunks = cached_index
    chunks = [
        *chunks,
        chunks[0].model_copy(update={"chunk_id": "third_p004_c002", "text": "Different text"}),
    ]
    chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")
    save_index(
        index_dir,
        np.array([[2, 0, 0], [0, 3, 0], [0, 0, 4]], dtype=np.float32),
        EmbeddingManifest(
            model="offline-fixture",
            dimension=3,
            records=3,
            chunks_path=chunks_path,
            chunks_sha256=calculate_file_sha(chunks_path),
        ),
    )
    return index_dir, chunks


async def test_indexing_factory_only_builds_with_supplied_dependencies(
    writer_index: tuple[Path, list[Chunk]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from haystack.document_stores.in_memory import InMemoryDocumentStore
    from haystack.document_stores.types import DuplicatePolicy

    from mini_rag.haystack_pipeline.indexing import build_indexing_pipeline

    def deny_execution(*args: object, **kwargs: object) -> None:
        pytest.fail("Factory must not execute indexing during construction")

    monkeypatch.setattr(Pipeline, "run", deny_execution)
    monkeypatch.setattr(Pipeline, "run_async", deny_execution)
    loader = IndexLoader(writer_index[0])
    store = InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False)
    pipeline = build_indexing_pipeline(loader, store, DuplicatePolicy.SKIP)
    assert isinstance(pipeline, Pipeline)
    assert pipeline.get_component("vector_loader") is loader
    writer = pipeline.get_component("doc_writer")
    assert writer.document_store is store
    assert writer.policy is DuplicatePolicy.SKIP
    assert store.count_documents() == 0


@pytest.mark.parametrize("policy_name, second_count", [("SKIP", 0), ("OVERWRITE", 3)])
async def test_indexing_preserves_cached_documents_and_repeat_write_counts(
    writer_index: tuple[Path, list[Chunk]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy_name: str,
    second_count: int,
) -> None:
    from haystack.document_stores.in_memory import InMemoryDocumentStore
    from haystack.document_stores.types import DuplicatePolicy

    from mini_rag.haystack_pipeline.indexing import build_indexing_pipeline

    def deny_embedding(*args: object, **kwargs: object) -> None:
        pytest.fail("Indexing must reuse cached embeddings")

    # Any use of the existing document embedding path is forbidden, even offline.
    from openai import AsyncOpenAI

    monkeypatch.setattr(AsyncOpenAI, "__init__", deny_embedding)
    index_dir, chunks = writer_index
    before = snapshot(tmp_path)
    store = InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False)
    pipeline = build_indexing_pipeline(IndexLoader(index_dir), store, DuplicatePolicy[policy_name])
    for expected_count in (3, second_count):
        result = await pipeline.run_async({})
        assert result["doc_writer"]["documents_written"] == expected_count
        assert store.count_documents() == 3
        by_id = {doc.id: doc for doc in store.filter_documents()}
        assert set(by_id) == {chunk.chunk_id for chunk in chunks}
        for chunk, row in zip(chunks, ([2, 0, 0], [0, 3, 0], [0, 0, 4]), strict=True):
            stored = by_id[chunk.chunk_id]
            assert stored.content == chunk.text
            assert stored.meta == chunk.model_dump(mode="json", exclude={"text"})
            np.testing.assert_allclose(stored.embedding, row, rtol=0, atol=1e-7)
        # Non-unit vectors distinguish raw cosine from dot product and catch row swaps.
        assert store.embedding_similarity_function == "cosine"
        hits = store.embedding_retrieval([0.0, 1.0, 0.0], top_k=3, scale_score=False)
        assert hits[0].id == chunks[1].chunk_id
        assert hits[0].score == pytest.approx(1.0, abs=1e-7)
        assert all(hit.score == pytest.approx(0.0, abs=1e-7) for hit in hits[1:])
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("policy_name, expected_text", [("SKIP", "old"), ("OVERWRITE", "new")])
async def test_indexing_honors_policy_for_an_existing_id(
    writer_index: tuple[Path, list[Chunk]], policy_name: str, expected_text: str
) -> None:
    from haystack.document_stores.in_memory import InMemoryDocumentStore
    from haystack.document_stores.types import DuplicatePolicy

    from mini_rag.haystack_pipeline.indexing import build_indexing_pipeline

    index_dir, chunks = writer_index
    store = InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False)
    store.write_documents([Document(id=chunks[0].chunk_id, content="old", embedding=[1, 0, 0])])
    pipeline = build_indexing_pipeline(IndexLoader(index_dir), store, DuplicatePolicy[policy_name])
    result = await pipeline.run_async({})
    assert result["doc_writer"]["documents_written"] == (2 if policy_name == "SKIP" else 3)
    stored = {doc.id: doc for doc in store.filter_documents()}
    assert stored[chunks[0].chunk_id].content == (
        "old" if expected_text == "old" else chunks[0].text
    )
    assert store.count_documents() == 3


async def test_indexing_rejects_invalid_cache_before_writing(
    writer_index: tuple[Path, list[Chunk]],
) -> None:
    from haystack.core.errors import PipelineRuntimeError
    from haystack.document_stores.in_memory import InMemoryDocumentStore
    from haystack.document_stores.types import DuplicatePolicy

    from mini_rag.haystack_pipeline.indexing import build_indexing_pipeline

    index_dir, _ = writer_index
    (index_dir / "embeddings.npy").unlink()
    store = InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False)
    existing = Document(id="unrelated", content="keep me", embedding=[1.0, 0.0, 0.0])
    store.write_documents([existing])
    pipeline = build_indexing_pipeline(IndexLoader(index_dir), store, DuplicatePolicy.SKIP)
    with pytest.raises(PipelineRuntimeError) as error:
        await pipeline.run_async({})
    assert isinstance(error.value.__cause__, FileNotFoundError)
    assert store.filter_documents() == [existing]
