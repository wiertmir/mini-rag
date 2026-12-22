import json
import os
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import rich_struct.log
from deepdiff import DeepDiff
from haystack import Document, Pipeline
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DocumentStore, DuplicatePolicy

from mini_rag.haystack_pipeline.components import IndexLoader, IndexRunManifest, SourceIdentity
from mini_rag.haystack_pipeline.errors import DocumentIndexStaleError, DocumentStoreMismatchError

logger = rich_struct.log.get_logger()


DEFAULT_HAYSTACK_STORE_PATH: Final[Path] = Path("index/haystack_store.json")
DEFAULT_HAYSTACK_MANIFEST_PATH: Final[Path] = Path("index/haystack_manifest.json")


@dataclass(frozen=True)
class DocumentImportResult:
    store: DocumentStore
    source_identity: SourceIdentity
    documents_written: int
    final_doc_number: int


async def import_index_data_async(
    index_dir: Path,
    chunks_path: Path | None = None,
    document_path: Path = DEFAULT_HAYSTACK_STORE_PATH,
    manifest_path: Path = DEFAULT_HAYSTACK_MANIFEST_PATH,
    duplicate_policy: DuplicatePolicy = DuplicatePolicy.OVERWRITE,
    rebuild: bool = False,
) -> DocumentImportResult:
    _ensure_distinct_output_paths(document_path, manifest_path)

    doc_store: InMemoryDocumentStore

    if rebuild or (not document_path.exists() and not manifest_path.exists()):
        logger.warning("Rebuilding new document store")
        doc_store = InMemoryDocumentStore(embedding_similarity_function="cosine")
        prev_index_run_manifest = None
    else:
        doc_store, prev_index_run_manifest = load_document_data(
            document_path, manifest_path
        ).unpack()

    logger.info("Loading index/vector data from {}", index_dir)
    if chunks_path is not None:
        logger.info("... and using chunks ovewrite from {}", chunks_path)

    pipeline = build_indexing_pipeline(doc_store, duplicate_policy)

    result = await pipeline.run_async(
        data={"vector_loader": {"index_dir": index_dir, "chunks_path": chunks_path}},
        include_outputs_from={"vector_loader"},
    )

    new_source_identity: SourceIdentity = result["vector_loader"]["source_identity"]
    documents: list[Document] = result["vector_loader"]["documents"]
    documents_written: int = result["doc_writer"]["documents_written"]

    if prev_index_run_manifest is not None:
        diff = DeepDiff(prev_index_run_manifest.source_identity, new_source_identity)
        if diff:
            raise DocumentIndexStaleError(
                f"Saved source identity and new one differ. Plase REBUILD.\n{diff}"
            )

    stored_documents = doc_store.filter_documents()
    expected_by_id = {document.id: document for document in documents}
    stored_by_id = {document.id: document for document in stored_documents}
    if (
        len(documents) != len(expected_by_id)
        or len(stored_documents) != len(stored_by_id)
        or expected_by_id.keys() != stored_by_id.keys()
    ):
        raise DocumentStoreMismatchError("Document store count or IDs differ from loaded documents")

    for document_id, expected in expected_by_id.items():
        stored = stored_by_id[document_id]
        for field in ("content", "meta", "embedding"):
            if getattr(stored, field) != getattr(expected, field):
                raise DocumentStoreMismatchError(
                    f"Document store {field} differs for document {document_id!r}"
                )

    index_run_manifest = IndexRunManifest(
        index_dir=index_dir,
        store_path=document_path,
        duplicate_policy=duplicate_policy,
        rebuild=rebuild,
        source_identity=new_source_identity,
        documents_written=documents_written,
        documents_in_store=len(stored_documents),
    )
    save_document_data(doc_store, index_run_manifest, document_path, manifest_path)

    return DocumentImportResult(
        store=doc_store,
        source_identity=new_source_identity,
        documents_written=documents_written,
        final_doc_number=len(stored_documents),
    )


@dataclass(frozen=True)
class DocumentStoreData:
    store: InMemoryDocumentStore
    index_run_manifest: IndexRunManifest

    def unpack(self) -> tuple[InMemoryDocumentStore, IndexRunManifest]:
        return self.store, self.index_run_manifest


def load_document_data(
    document_path: Path = DEFAULT_HAYSTACK_STORE_PATH,
    manifest_path: Path = DEFAULT_HAYSTACK_MANIFEST_PATH,
) -> DocumentStoreData:
    logger.info("Loading document data from {}", document_path)
    store = InMemoryDocumentStore.load_from_disk(str(document_path))

    if store.embedding_similarity_function != "cosine":
        raise ValueError(
            f"Expected store similarity 'cosine', got {store.embedding_similarity_function!r}"
        )

    logger.info("Loading run manifest from {}", manifest_path)
    with open(manifest_path, mode="r", encoding="utf-8") as manifest_file:
        data = json.load(manifest_file)
    index_run_manifest = IndexRunManifest.model_validate(data)

    return DocumentStoreData(store=store, index_run_manifest=index_run_manifest)


def save_document_data(
    store: InMemoryDocumentStore,
    index_run_manifest: IndexRunManifest,
    document_path: Path = DEFAULT_HAYSTACK_STORE_PATH,
    manifest_path: Path = DEFAULT_HAYSTACK_MANIFEST_PATH,
):
    _ensure_distinct_output_paths(document_path, manifest_path)

    document_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        _temporary_sibling(document_path) as tmp_doc_path,
        _temporary_sibling(manifest_path) as tmp_manifest_path,
    ):
        logger.debug("Saving store documents to {}", tmp_doc_path)
        store.save_to_disk(str(tmp_doc_path))

        logger.debug("Saving index run manifest to {}", tmp_manifest_path)
        tmp_manifest_path.write_text(index_run_manifest.model_dump_json(indent=2), encoding="utf-8")

        logger.info("Saving store documents to {}", document_path)
        tmp_doc_path.replace(document_path)

        logger.info("Saving index run manifest to {}", manifest_path)
        tmp_manifest_path.replace(manifest_path)


def _ensure_distinct_output_paths(document_path: Path, manifest_path: Path) -> None:
    if os.path.normcase(document_path.resolve()) == os.path.normcase(manifest_path.resolve()):
        raise ValueError(
            f"Store path and manifest path must be different files, both are {document_path}"
        )


@contextmanager
def _temporary_sibling(target: Path) -> Generator[Path]:
    # Staging next to the target keeps the final replace on one filesystem
    # and keeps same-named targets in different folders from colliding.
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
    finally:
        tmp_path.unlink(missing_ok=True)


def build_indexing_pipeline(
    doc_store: DocumentStore, duplicate_policy: DuplicatePolicy
) -> Pipeline:
    pipeline = Pipeline()

    doc_writer = DocumentWriter(doc_store, duplicate_policy)

    loader = IndexLoader()

    pipeline.add_component("vector_loader", loader)
    pipeline.add_component("doc_writer", doc_writer)

    pipeline.connect("vector_loader.documents", "doc_writer.documents")

    return pipeline


GRAPH_SIMILARITY_FUNC: Final = "cosine"
GRAPH_INDEX: Final[str] = "mini-rag-indexing"
GRAPH_SHARED: Final[bool] = False


def save_indexing_graph(path: Path) -> None:
    logger.info("Saving index graph to {}", path)

    store = InMemoryDocumentStore(
        embedding_similarity_function=GRAPH_SIMILARITY_FUNC, index=GRAPH_INDEX, shared=GRAPH_SHARED
    )
    pipeline = build_indexing_pipeline(store, DuplicatePolicy.OVERWRITE)

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, mode="w", encoding="utf-8") as graph_file:
        pipeline.dump(graph_file)


def load_indexing_graph(path: Path) -> Pipeline:
    with open(path, mode="r", encoding="utf-8") as graph_file:
        pipeline = Pipeline.load(
            graph_file, allowed_modules=["mini_rag.haystack_pipeline.components"], unsafe=False
        )

    return pipeline
