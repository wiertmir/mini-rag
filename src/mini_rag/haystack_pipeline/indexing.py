import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import rich_struct.log
from deepdiff import DeepDiff
from haystack import Pipeline
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DocumentStore, DuplicatePolicy
from pydantic import BaseModel

from mini_rag.haystack_pipeline.errors import DocumentIndexStaleError, DocumentStoreMismatchError
from mini_rag.models import IngestManifestParameters

if TYPE_CHECKING:
    from mini_rag.haystack_pipeline.components import IndexLoader

logger = rich_struct.log.get_logger()


DEFAULT_HAYSTACK_STORE_PATH: Final[Path] = Path("index/haystack_store.json")
DEFAULT_SOURCE_IDENTITY_PATH: Final[Path] = Path("index/haystack_source_identity.json")


class SourceIdentity(BaseModel):
    chunks_sha256: str
    embeddings_sha256: str
    embedding_model: str
    embedding_dimension: int
    ingest_parameters: IngestManifestParameters

    @classmethod
    def from_json_data(cls, data: object) -> "SourceIdentity":
        if not isinstance(data, dict):
            raise ValueError("source identity: expected a JSON object")  # noqa: TRY004

        string_fields = ("chunks_sha256", "embeddings_sha256", "embedding_model")
        for field_name in string_fields:
            if field_name not in data:
                raise ValueError(f"{field_name}: required field is missing")
            if not isinstance(data[field_name], str):
                raise ValueError(f"{field_name}: expected a string")  # noqa: TRY004

        if "embedding_dimension" not in data:
            raise ValueError("embedding_dimension: required field is missing")
        embedding_dimension = data["embedding_dimension"]
        if (
            isinstance(embedding_dimension, bool)
            or not isinstance(embedding_dimension, int)
            or embedding_dimension <= 0
        ):
            raise ValueError("embedding_dimension: expected a positive integer")

        if "ingest_parameters" not in data:
            raise ValueError("ingest_parameters: required field is missing")
        ingest_parameters = data["ingest_parameters"]
        if not isinstance(ingest_parameters, dict):
            raise ValueError("ingest_parameters: expected a JSON object")  # noqa: TRY004

        return cls(**data)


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
    identity_path: Path = DEFAULT_SOURCE_IDENTITY_PATH,
    duplicate_policy: DuplicatePolicy = DuplicatePolicy.OVERWRITE,
    rebuild: bool = False,
) -> DocumentImportResult:
    from mini_rag.haystack_pipeline.components import IndexLoader

    doc_store: InMemoryDocumentStore
    if rebuild or (not document_path.exists() and not identity_path.exists()):
        logger.warning("Rebuilding new document store")
        doc_store = InMemoryDocumentStore(embedding_similarity_function="cosine")
        source_identity = None
    else:
        doc_store, source_identity = load_document_data(document_path, identity_path).unpack()

    logger.info("Loading index/vector data from {}", index_dir)
    if chunks_path is not None:
        logger.info("... and using chunks ovewrite from {}", chunks_path)

    pipeline = build_indexing_pipeline(
        IndexLoader(index_dir, chunks_path), doc_store, duplicate_policy
    )

    result = await pipeline.run_async(data={}, include_outputs_from={"vector_loader"})

    new_source_identity = result["vector_loader"]["source_identity"]
    documents = result["vector_loader"]["documents"]
    documents_written = result["doc_writer"]["documents_written"]

    if source_identity is not None:
        diff = DeepDiff(source_identity, new_source_identity)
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

    save_document_data(doc_store, new_source_identity, document_path, identity_path)

    return DocumentImportResult(
        doc_store, new_source_identity, documents_written, len(stored_documents)
    )


@dataclass(frozen=True)
class DocumentStoreData:
    store: InMemoryDocumentStore
    source_identity: SourceIdentity

    def unpack(self) -> tuple[InMemoryDocumentStore, SourceIdentity]:
        return self.store, self.source_identity


def load_document_data(
    document_path: Path = DEFAULT_HAYSTACK_STORE_PATH,
    identity_path: Path = DEFAULT_SOURCE_IDENTITY_PATH,
) -> DocumentStoreData:
    logger.info("Loading document data from {}", document_path)
    store = InMemoryDocumentStore.load_from_disk(str(document_path))

    if store.embedding_similarity_function != "cosine":
        raise ValueError(
            f"Expected store similarity 'cosine', got {store.embedding_similarity_function!r}"
        )

    logger.info("Loading document source identity from {}", identity_path)
    with open(identity_path, mode="r", encoding="utf-8") as identity_file:
        data = json.load(identity_file)
    source_identity = SourceIdentity.from_json_data(data)

    return DocumentStoreData(store=store, source_identity=source_identity)


def save_document_data(
    store: InMemoryDocumentStore,
    source_identity: SourceIdentity,
    document_path: Path = DEFAULT_HAYSTACK_STORE_PATH,
    identity_path: Path = DEFAULT_SOURCE_IDENTITY_PATH,
):
    document_path.parent.mkdir(parents=True, exist_ok=True)
    identity_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=document_path.parent) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        tmp_doc_path = tmp_dir / document_path.name
        logger.debug("Saving store documents to {}", tmp_doc_path)
        store.save_to_disk(str(tmp_doc_path))

        tmp_identity_path = tmp_dir / identity_path.name
        logger.debug("Saving source identity to {}", tmp_identity_path)

        with open(tmp_identity_path, mode="w", encoding="utf-8") as source_identity_file:
            json.dump(source_identity.model_dump(mode="json"), source_identity_file, indent=2)

        logger.info("Saving store documents to {}", document_path)
        tmp_doc_path.replace(document_path)

        logger.info("Saving source identity to {}", identity_path)
        tmp_identity_path.replace(identity_path)


def build_indexing_pipeline(
    loader: "IndexLoader", doc_store: DocumentStore, duplicate_policy: DuplicatePolicy
) -> Pipeline:
    pipeline = Pipeline()

    doc_writer = DocumentWriter(doc_store, duplicate_policy)

    pipeline.add_component("vector_loader", loader)
    pipeline.add_component("doc_writer", doc_writer)

    pipeline.connect("vector_loader.documents", "doc_writer.documents")

    return pipeline
