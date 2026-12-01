"""Offline tests for saving and loading the indexing graph (#90)."""

import asyncio
import json
import os
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from haystack import Pipeline
from haystack.components.writers import DocumentWriter
from haystack.core.errors import DeserializationError
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy

import mini_rag
from mini_rag.haystack_pipeline.components import IndexLoader
from mini_rag.haystack_pipeline.indexing import (
    build_indexing_pipeline,
    load_indexing_graph,
    save_indexing_graph,
)
from mini_rag.models import Chunk
from mini_rag.storage import save_index

COMMITTED_GRAPH = Path(__file__).resolve().parents[1] / "config" / "haystack-indexing.yaml"
LOOPBACK = {"127.0.0.1", "::1", "localhost"}
FIXTURE_TEXT = "Unique fixture sentence about glaciers"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Windows event loops connect a loopback socketpair; anything else fails.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def deny_network(*args: object, **kwargs: object) -> None:
        pytest.fail("Indexing graph attempted network access")

    def guard(real: Callable[[socket.socket, Any], Any]) -> Callable[[socket.socket, Any], Any]:
        def connect(sock: socket.socket, address: Any) -> Any:
            if isinstance(address, tuple) and address[0] in LOOPBACK:
                return real(sock, address)
            return deny_network()

        return connect

    monkeypatch.setattr(socket.socket, "connect", guard(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard(socket.socket.connect_ex))
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    chunks = [
        Chunk(
            chunk_id=f"{doc}_p001_c001",
            document_id=doc,
            title=f"Title {doc}",
            collection="offline",
            source_path=Path("sources") / f"{doc}.pdf",
            source_url=f"https://example.test/{doc}.pdf",
            page=1,
            page_end=1,
            text=f"{FIXTURE_TEXT} {doc}",
            token_count=7,
        )
        for doc in ("b", "a")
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
        "summary": {"documents": 2, "pages": 2, "chunks": 2, "errors": 0},
        "documents": [],
        "errors": [],
    }
    (tmp_path / "ingest_manifest_fixture.json").write_text(json.dumps(ingest), encoding="utf-8")
    matrix = np.array([[2, 0, 0], [0, 3, 0]], dtype=np.float32)
    save_index(tmp_path / "index", matrix, "offline-fixture", chunks_path)
    return tmp_path / "index"


def store_of(pipeline: Pipeline) -> InMemoryDocumentStore:
    writer = pipeline.get_component("doc_writer")
    assert isinstance(writer, DocumentWriter)
    store = writer.document_store
    assert isinstance(store, InMemoryDocumentStore)
    return store


async def import_with(pipeline: Pipeline, index_dir: Path) -> list[tuple[str, str, list[float]]]:
    await pipeline.run_async({"vector_loader": {"index_dir": index_dir}})
    store = store_of(pipeline)
    return sorted(
        (doc.id, doc.content or "", [float(x) for x in doc.embedding or []])
        for doc in store.filter_documents()
    )


def test_committed_yaml_matches_what_the_code_writes_now(tmp_path: Path) -> None:
    fresh = tmp_path / "new" / "folder" / "graph.yaml"
    save_indexing_graph(fresh)
    # read_text normalizes line endings, so a CRLF checkout on Windows still compares equal.
    assert fresh.read_text(encoding="utf-8") == COMMITTED_GRAPH.read_text(encoding="utf-8")


def test_saving_twice_gives_the_same_file_and_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "graph.yaml"
    path.write_text("old content", encoding="utf-8")
    save_indexing_graph(path)
    first = path.read_bytes()
    save_indexing_graph(path)
    assert path.read_bytes() == first
    assert b"old content" not in first


def test_loaded_graph_has_the_agreed_components_and_store_settings() -> None:
    pipeline = load_indexing_graph(COMMITTED_GRAPH)

    assert isinstance(pipeline.get_component("vector_loader"), IndexLoader)
    writer = pipeline.get_component("doc_writer")
    assert isinstance(writer, DocumentWriter)
    assert writer.policy is DuplicatePolicy.OVERWRITE
    store = writer.document_store
    assert isinstance(store, InMemoryDocumentStore)
    assert store.embedding_similarity_function == "cosine"
    assert store.index == "mini-rag-indexing"
    assert store.count_documents() == 0
    assert (
        pipeline.to_dict()
        == build_indexing_pipeline(
            InMemoryDocumentStore(
                embedding_similarity_function="cosine", index="mini-rag-indexing", shared=False
            ),
            DuplicatePolicy.OVERWRITE,
        ).to_dict()
    )


async def test_loaded_graph_imports_the_same_documents_as_the_factory(index_dir: Path) -> None:
    from_yaml = await import_with(load_indexing_graph(COMMITTED_GRAPH), index_dir)
    factory = build_indexing_pipeline(
        InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False),
        DuplicatePolicy.OVERWRITE,
    )
    from_code = await import_with(factory, index_dir)

    assert from_yaml == from_code
    assert [doc_id for doc_id, _, _ in from_yaml] == ["a_p001_c001", "b_p001_c001"]


async def test_two_graphs_loaded_from_one_yaml_do_not_share_documents(index_dir: Path) -> None:
    first = load_indexing_graph(COMMITTED_GRAPH)
    second = load_indexing_graph(COMMITTED_GRAPH)

    await import_with(first, index_dir)

    assert store_of(first).count_documents() == 2
    assert store_of(second).count_documents() == 0


async def test_yaml_holds_no_documents_or_vectors(index_dir: Path, tmp_path: Path) -> None:
    pipeline = load_indexing_graph(COMMITTED_GRAPH)
    await import_with(pipeline, index_dir)

    dumped = pipeline.dumps()
    committed = COMMITTED_GRAPH.read_text(encoding="utf-8")
    for text in (dumped, committed):
        assert FIXTURE_TEXT not in text
        assert "a_p001_c001" not in text
        assert "3.0" not in text  # a vector value from the fixture matrix
    assert str(index_dir) not in dumped


@pytest.mark.parametrize(
    "replacement",
    ["mini_rag.haystack_pipeline.indexing.IndexLoader", "os.system"],
    ids=["other-mini-rag-module", "os"],
)
def test_class_outside_components_module_is_refused(tmp_path: Path, replacement: str) -> None:
    text = COMMITTED_GRAPH.read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        text.replace("mini_rag.haystack_pipeline.components.IndexLoader", replacement),
        encoding="utf-8",
    )

    with pytest.raises(DeserializationError, match="allowlist"):
        load_indexing_graph(bad)


def test_missing_yaml_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_indexing_graph(tmp_path / "missing.yaml")


async def test_fresh_process_loads_the_yaml_and_imports(index_dir: Path, tmp_path: Path) -> None:
    script = (
        "import asyncio, json, sys\n"
        "from pathlib import Path\n"
        "from mini_rag.haystack_pipeline.indexing import load_indexing_graph\n"
        "p = load_indexing_graph(Path(sys.argv[1]))\n"
        "asyncio.run(p.run_async({'vector_loader': {'index_dir': Path(sys.argv[2])}}))\n"
        "store = p.get_component('doc_writer').document_store\n"
        "print(json.dumps(sorted([d.id, d.content, list(d.embedding)] "
        "for d in store.filter_documents())))\n"
    )
    src = str(Path(mini_rag.__file__).resolve().parents[1])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
        "HAYSTACK_TELEMETRY_ENABLED": "false",
        "DD_TRACE_ENABLED": "false",
    }
    env.pop("OPENAI_API_KEY", None)

    # In a thread, so the blocking subprocess call does not stall the test's event loop.
    done = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", script, str(COMMITTED_GRAPH), str(index_dir)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    rows = json.loads(done.stdout.strip().splitlines()[-1])
    assert [row[0] for row in rows] == ["a_p001_c001", "b_p001_c001"]
    assert rows[0][2] == [0.0, 3.0, 0.0]
    assert rows[1][1] == f"{FIXTURE_TEXT} b"

    factory = build_indexing_pipeline(
        InMemoryDocumentStore(embedding_similarity_function="cosine", shared=False),
        DuplicatePolicy.OVERWRITE,
    )
    from_code = await import_with(factory, index_dir)
    assert rows == [[doc_id, text, vector] for doc_id, text, vector in from_code]
