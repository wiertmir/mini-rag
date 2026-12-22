import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import rich_struct.log
from haystack import Document, Pipeline, component
from haystack.components.embedders import OpenAITextEmbedder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.core.serialization import DeserializationCallbacks, default_from_dict, default_to_dict
from haystack.dataclasses import ChatMessage

from mini_rag.ask import resolve_citations
from mini_rag.haystack_pipeline.components import SourceIdentity
from mini_rag.haystack_pipeline.errors import InvalidDimensionError
from mini_rag.haystack_pipeline.indexing import (
    DEFAULT_HAYSTACK_MANIFEST_PATH,
    DEFAULT_HAYSTACK_STORE_PATH,
    DocumentStoreData,
    load_document_data,
)
from mini_rag.models import Answer, Chunk, LlmAnswer, SearchResult
from mini_rag.prompts import SYSTEM_PROMPT, build_context, build_user_prompt

logger = rich_struct.log.get_logger()


@runtime_checkable
class StructuredChatGenerator(Protocol):
    """LLM Chatting with structured outputs"""

    def run(
        self,
        messages: list[ChatMessage],
        *,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, list[ChatMessage]]: ...

    async def run_async(
        self,
        messages: list[ChatMessage],
        *,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, list[ChatMessage]]: ...


def documents_to_search_results(documents: list[Document]) -> list[SearchResult]:
    results: list[SearchResult] = []

    # Missing score/content is left to Pydantic, which raises ValidationError.
    for i, doc in enumerate(documents, start=1):
        results.append(
            SearchResult(
                rank=i,
                score=doc.score,  # type: ignore[arg-type]
                chunk=Chunk(
                    chunk_id=doc.id,
                    text=doc.content,  # type: ignore[arg-type]
                    document_id=doc.meta["document_id"],
                    title=doc.meta["title"],
                    collection=doc.meta["collection"],
                    source_path=doc.meta["source_path"],
                    source_url=doc.meta["source_url"],
                    page=doc.meta["page"],
                    page_end=doc.meta["page_end"],
                    token_count=doc.meta["token_count"],
                ),
            )
        )

    return results


async def run_haystack_query_async(
    pipeline: Pipeline,
    generator: StructuredChatGenerator,
    question: str,
    *,
    top_k: int,
    min_best_score: float | None = None,
) -> tuple[Answer, dict[str, Any]]:
    retrieval_start = time.perf_counter()
    result = await pipeline.run_async(
        data={
            "query_embedder": {"text": question},
            "tracer": {"question": question, "top_k": top_k},
            "retriever": {"top_k": top_k},
        }
    )
    retrieval_in_secs = time.perf_counter() - retrieval_start

    documents: list[Document] = result["tracer"]["documents"]
    trace = result["tracer"]["trace"]

    failed_answer, new_trace = apply_evidence_gate(documents, trace, min_best_score=min_best_score)
    if failed_answer is not None:
        new_trace["prompt_chars"] = None
        new_trace["raw_reply"] = None
        new_trace["answer"] = failed_answer.model_dump(mode="json")
        new_trace["timings_s"] = {"retrieval": retrieval_in_secs}
        return failed_answer, new_trace

    search_results = documents_to_search_results(documents)
    context_text, ref_map = build_context(search_results)

    system_message = ChatMessage.from_system(SYSTEM_PROMPT)

    user_prompt = build_user_prompt(question, context_text)
    new_trace["prompt_chars"] = len(user_prompt)
    user_message = ChatMessage.from_user(user_prompt)

    generation_start = time.perf_counter()
    result = await generator.run_async(
        [system_message, user_message], generation_kwargs={"response_format": LlmAnswer}
    )
    generation_in_s = time.perf_counter() - generation_start

    replies = result["replies"]
    reply_txt = replies[0].text if len(replies) == 1 else None
    if not reply_txt:
        raise ValueError("Haystack generator must return exactly one non-empty reply")

    new_trace["raw_reply"] = reply_txt
    llm_answer = LlmAnswer.model_validate_json(reply_txt)

    resolved_citations = resolve_citations(llm_answer, ref_map)

    if resolved_citations.non_empty_citations_error:
        logger.error("LLM failed to answer the question, but still returned non-empty cited refs")
    if resolved_citations.mismatched_citations:
        logger.warning(
            "LLM text answer cites aren't returned in cited refs too: {}",
            resolved_citations.mismatched_citations,
        )
    if resolved_citations.extra_references:
        logger.warning(
            "Some of the LLM returned cited refs aren't part of text answer: {}",
            resolved_citations.extra_references,
        )

    answer = Answer(
        answer=llm_answer.answer,
        citations=resolved_citations.resolved_citations,
        insufficient_evidence=llm_answer.insufficient_evidence,
        retrieved_chunk_ids=[doc.id for doc in documents],
    )
    new_trace["answer"] = answer.model_dump(mode="json")
    new_trace["timings_s"] = {"retrieval": retrieval_in_secs, "generation": generation_in_s}

    return answer, new_trace


@component
class QueryEmbeddingValidator:
    def __init__(self, expected_dimension: int):
        # Named after the init parameter so Haystack's default serialization finds it.
        self.expected_dimension = expected_dimension

    @component.output_types(embedding=list[float])
    def run(self, embedding: list[float]):
        if len(embedding) != self.expected_dimension:
            raise InvalidDimensionError(
                f"Query embedding dimension mismatch: expected {self.expected_dimension}, got {len(embedding)}"
            )

        return {"embedding": embedding}


@component
class QueryRetrievalTracer:
    def __init__(self, source_identity: SourceIdentity):
        self.source_identity = source_identity

    def to_dict(self) -> dict[str, Any]:
        return default_to_dict(self, source_identity=self.source_identity.model_dump(mode="json"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueryRetrievalTracer":
        # Copy so the caller's serialized data is not replaced with the typed model.
        init_params = dict(data.get("init_parameters", {}))
        if "source_identity" in init_params:
            init_params["source_identity"] = SourceIdentity.model_validate(
                init_params["source_identity"]
            )
        return default_from_dict(cls, {**data, "init_parameters": init_params})

    @component.output_types(documents=list[Document], trace=dict)
    def run(self, question: str, documents: list[Document], top_k: int):
        trace = {
            "question": question,
            "embedding_model": self.source_identity.embedding_model,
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
    """Build the query pipeline: embed question -> validate dimension -> retrieve -> trace.

    Pipeline inputs (``pipeline.run(data=...)``):
        query_embedder.text (str, required): question text to embed.
        tracer.question (str, required): question text recorded in the trace.
        tracer.top_k (int, required): top_k value recorded in the trace.
        retriever.top_k (int | None, optional): number of documents to retrieve.
            Pass the same value as ``tracer.top_k``; otherwise the store default is used.
        retriever.filters (dict | None, optional): metadata filters.
        retriever.scale_score (bool | None, optional): overrides ``scale_score=False``.
        retriever.return_embedding (bool | None, optional): include embeddings in documents.

    Pipeline results:
        tracer.documents (list[Document]): retrieved documents, ranked by score.
        tracer.trace (dict): question, embedding_model, top_k and per-hit rank, score,
            chunk_id, document_id, page and page_end.
        query_embedder.meta (dict): embedding API metadata (model, usage).
    """
    return build_query_pipeline_from_data(load_document_data(document_path, manifest_path))


def build_query_pipeline_from_data(data: DocumentStoreData) -> Pipeline:
    """Build the query pipeline: embed question -> validate dimension -> retrieve -> trace.

    Pipeline inputs (``pipeline.run(data=...)``):
        query_embedder.text (str, required): question text to embed.
        tracer.question (str, required): question text recorded in the trace.
        tracer.top_k (int, required): top_k value recorded in the trace.
        retriever.top_k (int | None, optional): number of documents to retrieve.
            Pass the same value as ``tracer.top_k``; otherwise the store default is used.
        retriever.filters (dict | None, optional): metadata filters.
        retriever.scale_score (bool | None, optional): overrides ``scale_score=False``.
        retriever.return_embedding (bool | None, optional): include embeddings in documents.

    Pipeline results:
        tracer.documents (list[Document]): retrieved documents, ranked by score.
        tracer.trace (dict): question, embedding_model, top_k and per-hit rank, score,
            chunk_id, document_id, page and page_end.
        query_embedder.meta (dict): embedding API metadata (model, usage).
    """
    pipeline = Pipeline()

    store, index_run_manifest = data.unpack()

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
            answer="I don't have enough evidence in the retrieved documents to answer this question.",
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
                answer="I don't have enough evidence in the retrieved documents to answer this question.",
                citations=[],
                insufficient_evidence=True,
                retrieved_chunk_ids=[doc.id for doc in documents],
            ), new_trace

    new_trace["evidence_gate"]["decision"] = "pass"

    return None, new_trace


def load_query_pipeline(pipeline_path: Path, data: DocumentStoreData) -> Pipeline:
    def deserialization_callback(component_name, component_class, init_params):
        if component_name == "retriever":
            init_params["document_store"] = data.store
            return

        source_identity = data.index_run_manifest.source_identity

        if component_name == "query_embedder":
            init_params["model"] = source_identity.embedding_model
            return

        if component_name == "validator":
            init_params["expected_dimension"] = source_identity.embedding_dimension
            return

        if component_name == "tracer":
            init_params["source_identity"] = source_identity

    with open(pipeline_path, "r", encoding="utf-8") as graph_file:
        pipeline = Pipeline.load(
            graph_file,
            allowed_modules=["mini_rag.haystack_pipeline.query"],
            callbacks=DeserializationCallbacks(deserialization_callback),
        )

    return pipeline
