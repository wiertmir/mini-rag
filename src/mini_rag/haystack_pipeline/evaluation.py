from pathlib import Path

import haystack
from haystack import Pipeline

from mini_rag.evaluation import evaluate_answers_async
from mini_rag.hashing import calculate_file_sha, calculate_text_sha
from mini_rag.haystack_pipeline.indexing import (
    DEFAULT_HAYSTACK_MANIFEST_PATH,
    DEFAULT_HAYSTACK_STORE_PATH,
    load_document_data,
)
from mini_rag.haystack_pipeline.query import (
    StructuredChatGenerator,
    build_query_pipeline_from_data,
    run_haystack_query_async,
)
from mini_rag.models import (
    Answer,
    AnswerEvaluationConfiguration,
    AnswerEvaluationIngestParameters,
    HaystackEvaluationDetails,
)
from mini_rag.prompts import SYSTEM_PROMPT


async def _run_haystack_query_async(
    pipeline: Pipeline,
    generator: StructuredChatGenerator,
    question: str,
    top_k: int,
    min_best_score: float | None,
) -> Answer:
    answer, _ = await run_haystack_query_async(
        pipeline, generator, question, top_k=top_k, min_best_score=min_best_score
    )
    return answer


async def evaluate_haystack(
    questions_path: Path,
    output_dir: Path,
    generator: StructuredChatGenerator,
    answer_model: str,
    *,
    document_path: Path = DEFAULT_HAYSTACK_STORE_PATH,
    manifest_path: Path = DEFAULT_HAYSTACK_MANIFEST_PATH,
    top_k: int = 5,
    min_best_score: float | None = None,
    force_overwrite: bool = False,
) -> None:
    documentStoreData = load_document_data(document_path, manifest_path)
    pipeline = build_query_pipeline_from_data(documentStoreData)

    source_identity = documentStoreData.index_run_manifest.source_identity

    answerEvaluationConfiguration = AnswerEvaluationConfiguration(
        answer_model=answer_model,
        top_k=top_k,
        embedding_model=source_identity.embedding_model,
        chunks_sha256=source_identity.chunks_sha256,
        ingest_parameters=AnswerEvaluationIngestParameters(
            tokenizer=source_identity.ingest_parameters.tokenizer,
            strategy=source_identity.ingest_parameters.strategy,
            chunk_size=source_identity.ingest_parameters.chunk_size,
            chunk_overlap=source_identity.ingest_parameters.chunk_overlap,
            min_chunk_tokens=source_identity.ingest_parameters.min_chunk_tokens,
            skip_patterns=source_identity.ingest_parameters.skip_patterns,
            box_pattern=source_identity.ingest_parameters.box_pattern,
        ),
        dataset_sha256=calculate_file_sha(questions_path),
        prompt_sha256=calculate_text_sha(SYSTEM_PROMPT),
    )

    haystackEvaluationDetails = HaystackEvaluationDetails(
        backend="haystack",
        haystack_version=haystack.__version__,  # type: ignore
        embeddings_sha256=source_identity.embeddings_sha256,
        store_sha256=calculate_file_sha(document_path),
        min_best_score=min_best_score,
    )

    await evaluate_answers_async(
        questions_path,
        output_dir,
        lambda q: _run_haystack_query_async(pipeline, generator, q, top_k, min_best_score),
        lambda: answerEvaluationConfiguration,
        force_overwrite,
        haystack=haystackEvaluationDetails,
    )
