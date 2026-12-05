from pathlib import Path
from typing import Any

from haystack import Document, Pipeline, component
from haystack.components.embedders import OpenAITextEmbedder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever

from mini_rag.haystack_pipeline.components import SourceIdentity
from mini_rag.haystack_pipeline.errors import InvalidDimensionError
from mini_rag.haystack_pipeline.indexing import (
    DEFAULT_HAYSTACK_MANIFEST_PATH,
    DEFAULT_HAYSTACK_STORE_PATH,
    load_document_data,
)
from mini_rag.models import Answer


@component
class QueryEmbeddingValidator:
    def __init__(self, expected_dimension: int):
        self._expected_dimension = expected_dimension

    @component.output_types(embedding=list[float])
    def run(self, embedding: list[float]):
        if len(embedding) != self._expected_dimension:
            raise InvalidDimensionError(
                f"Query embedding dimension mismatch: expected {self._expected_dimension}, got {len(embedding)}"
            )

        return {"embedding": embedding}


@component
class QueryRetrievalTracer:
    def __init__(self, source_identity: SourceIdentity):
        self._source_identity = source_identity

    @component.output_types(documents=list[Document], trace=dict)
    def run(self, question: str, documents: list[Document], top_k: int):
        trace = {
            "question": question,
            "embedding_model": self._source_identity.embedding_model,
            "top_k": top_k,
            "hits": [
                {
                    "rank": rank,
                    "score": doc.score,
                    "chunk_id": doc.id,
                    "document_id": doc.meta["document_id"],
                    "page": doc.meta["page"],
                    "page_end": doc.meta["page_end"],
                }
                for rank, doc in enumerate(documents, start=1)
            ],
        }

        return {"documents": documents, "trace": trace}


def build_query_pipeline(
    document_path: Path = DEFAULT_HAYSTACK_STORE_PATH,
    manifest_path: Path = DEFAULT_HAYSTACK_MANIFEST_PATH,
) -> Pipeline:
    pipeline = Pipeline()

    store, index_run_manifest = load_document_data(document_path, manifest_path).unpack()

    query_embedder = OpenAITextEmbedder(model=index_run_manifest.source_identity.embedding_model)
    pipeline.add_component("query_embedder", query_embedder)

    validator = QueryEmbeddingValidator(index_run_manifest.source_identity.embedding_dimension)
    pipeline.add_component("validator", validator)
    pipeline.connect("query_embedder", "validator")

    retriever = InMemoryEmbeddingRetriever(store, scale_score=False)
    pipeline.add_component("retriever", retriever)
    pipeline.connect("validator.embedding", "retriever.query_embedding")

    tracer = QueryRetrievalTracer(index_run_manifest.source_identity)
    pipeline.add_component("tracer", tracer)
    pipeline.connect("retriever.documents", "tracer.documents")

    return pipeline


def apply_evidence_gate(
    documents: list[Document], trace: dict[str, Any], *, min_best_score: float | None = None
) -> tuple[Answer | None, dict[str, Any]]:
    new_trace = trace.copy()

    new_trace["evidence_gate"] = {
        "min_best_score": min_best_score,
        "best_score": None,
        "decision": "empty",
    }

    if len(documents) == 0:
        return Answer(
            answer="I don't have enough evidence in the retrieved documents to answer this question. No of documents=0",
            citations=[],
            insufficient_evidence=True,
            retrieved_chunk_ids=[],
        ), new_trace
    else:
        best_score = documents[0].score
        if not isinstance(best_score, float):
            raise ValueError(
                f"Evidence-gate documents must have retrieval scores. Document's (id: {documents[0].id}) score is not float: '{best_score}'"
            )

        new_trace["evidence_gate"]["best_score"] = best_score

        if min_best_score is not None and best_score < min_best_score:
            new_trace["evidence_gate"]["decision"] = "below_threshold"

            return Answer(
                answer=f"I don't have enough evidence in the retrieved documents to answer this question. Best score {best_score} < {min_best_score}",
                citations=[],
                insufficient_evidence=True,
                retrieved_chunk_ids=[doc.id for doc in documents],
            ), new_trace

    new_trace["evidence_gate"]["decision"] = "pass"

    return None, new_trace
