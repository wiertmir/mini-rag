from haystack import Pipeline
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DocumentStore, DuplicatePolicy

from mini_rag.haystack_pipeline.components import IndexLoader


def build_indexing_pipeline(
    loader: IndexLoader, doc_store: DocumentStore, duplicate_policy: DuplicatePolicy
) -> Pipeline:
    pipeline = Pipeline()

    doc_writer = DocumentWriter(doc_store, duplicate_policy)

    pipeline.add_component("vector_loader", loader)
    pipeline.add_component("doc_writer", doc_writer)

    pipeline.connect("vector_loader.documents", "doc_writer.documents")

    return pipeline
