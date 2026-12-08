import json
from pathlib import Path
from typing import Any

import aiofiles
import asyncstdlib as a_std
import haystack
import rich_struct.log

from mini_rag.errors import OutputAlreadyExists
from mini_rag.evaluation import evaluate_answers_async, load_questions_async
from mini_rag.hashing import calculate_file_sha, calculate_text_sha
from mini_rag.haystack_pipeline.indexing import (
    DEFAULT_HAYSTACK_MANIFEST_PATH,
    DEFAULT_HAYSTACK_STORE_PATH,
    load_document_data,
)
from mini_rag.haystack_pipeline.query import (
    StructuredChatGenerator,
    build_query_pipeline_from_data,
    load_query_pipeline,
    run_haystack_query_async,
)
from mini_rag.models import (
    Answer,
    AnswerEvaluationConfiguration,
    AnswerEvaluationIngestParameters,
    HaystackEvaluationDetails,
)
from mini_rag.prompts import SYSTEM_PROMPT

logger = rich_struct.log.get_logger()


async def evaluate_haystack_async(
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
    pipeline_path: Path | None = None,
    trace_path: Path | None = None,
    traced_question_id: str = "Q02",
) -> None:
    documentStoreData = load_document_data(document_path, manifest_path)

    if pipeline_path is None:
        pipeline = build_query_pipeline_from_data(documentStoreData)
    else:
        pipeline = load_query_pipeline(pipeline_path, documentStoreData)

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

    traced_question = None
    traced_question_trace: dict[str, Any] | None = None
    if trace_path is not None:
        if trace_path.exists() and not force_overwrite:
            raise OutputAlreadyExists(
                f"The trace file {trace_path} already exists. Use --force-overwrite to overwrite."
            )

        questions_list = await a_std.list(load_questions_async(questions_path))
        q_traced = next(filter(lambda q: q.id == traced_question_id, questions_list), None)
        if q_traced is None:
            raise ValueError(
                f"The file {questions_path} doesn't contain question with id '{traced_question_id}'"
            )
        traced_question = q_traced.question
        same_questions = list(filter(lambda q: q.question == traced_question, questions_list))
        if len(same_questions) > 1:
            raise ValueError(
                f"The '{traced_question_id}' question is not unique. It's shared by {', '.join(sq.id for sq in same_questions)}"
            )

    async def answer_question_async(question: str) -> Answer:
        nonlocal traced_question_trace

        answer, trace = await run_haystack_query_async(
            pipeline, generator, question, top_k=top_k, min_best_score=min_best_score
        )
        if question == traced_question:
            traced_question_trace = trace

        return answer

    await evaluate_answers_async(
        questions_path,
        output_dir,
        answer_question_async,
        lambda: answerEvaluationConfiguration,
        force_overwrite,
        haystack=haystackEvaluationDetails,
    )

    if trace_path is not None:
        if traced_question_trace is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            async with aiofiles.open(trace_path, mode="w", encoding="utf-8") as trace_file:
                await trace_file.write(json.dumps(traced_question_trace, indent=2))
            logger.info("Saved trace for {} to {}", traced_question_id, trace_path)
        else:
            logger.error(
                "No trace was produced for {}. You can find the error record in `baseline.jsonl`",
                traced_question_id,
            )
