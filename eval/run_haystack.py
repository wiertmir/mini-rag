import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

import rich_struct.log
from haystack import DeserializationError
from haystack.components.generators.chat import OpenAIChatGenerator
from openai import OpenAIError

from mini_rag.haystack_pipeline.evaluation import evaluate_haystack_async
from mini_rag.haystack_pipeline.indexing import (
    DEFAULT_HAYSTACK_MANIFEST_PATH,
    DEFAULT_HAYSTACK_STORE_PATH,
)
from mini_rag.helpers import ErrorHandler

logger = rich_struct.log.get_logger()


async def _run_async(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Evaluates answers from the saved Haystack query graph against a set of questions and expected answers"
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        help="Path to the saved query graph YAML, e.g. 'config/haystack-query.yaml'",
    )
    parser.add_argument("--store", type=str, help="Path to the persisted Haystack document store")
    parser.add_argument("--manifest", type=str, help="Path to the index run manifest of that store")
    parser.add_argument(
        "--questions", type=str, required=True, help="Path to the file with questions and answers"
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Results directory")
    parser.add_argument(
        "--answer-model", type=str, required=True, help="Open AI model to use to answer questions"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="How many search results to use in the question context",
    )
    parser.add_argument(
        "--min-best-score",
        type=float,
        default=None,
        help=" Refuse to answer when the best retrieval score is below this value",
    )
    parser.add_argument(
        "--trace", type=str, default=None, help="Save the query trace to this JSON file"
    )
    parser.add_argument("--traced-question-id", type=str, default="Q02")
    parser.add_argument(
        "--force-overwrite",
        action="store_true",
        default=False,
        help="If set, existing results and trace will be overwritten",
    )
    args = parser.parse_args(argv)

    questions_path = Path(args.questions)
    output_dir_path = Path(args.output_dir)
    answer_model: str = args.answer_model
    logger.info(
        "Starting evaluation script with questions in '{}' and results folder at '{}'. LLM='{}'",
        questions_path,
        output_dir_path,
        answer_model,
    )
    logger.info("\t ... with top-k={}", args.top_k)

    pipeline_path = None
    if args.pipeline is not None:
        pipeline_path = Path(args.pipeline)
        logger.info("\t ... using pipeline saved at {}", pipeline_path)
    store_path = DEFAULT_HAYSTACK_STORE_PATH
    if args.store is not None:
        store_path = Path(args.store)
    logger.info("\t ... using Haystack document store saved at {}", store_path)
    manifest_path = DEFAULT_HAYSTACK_MANIFEST_PATH
    if args.manifest is not None:
        manifest_path = Path(args.manifest)
    logger.info("\t ... using index run manifest from {}", manifest_path)
    if args.min_best_score is not None:
        logger.info("\t ... with min_best_score={}", args.min_best_score)
    logger.info("\t ... with force-overwrite={}", args.force_overwrite)
    trace_path = None
    if args.trace is not None:
        trace_path = Path(args.trace)
        logger.info(
            "\t ... with {}'s question query trace being saved to {}",
            args.traced_question_id,
            trace_path,
        )

    ai_generator = OpenAIChatGenerator(model=answer_model)

    await evaluate_haystack_async(
        questions_path,
        output_dir_path,
        ai_generator,
        answer_model,
        document_path=store_path,
        manifest_path=manifest_path,
        pipeline_path=pipeline_path,
        top_k=args.top_k,
        min_best_score=args.min_best_score,
        force_overwrite=args.force_overwrite,
        trace_path=trace_path,
        traced_question_id=args.traced_question_id,
    )


def main(argv: Sequence[str] | None = None) -> None:
    with ErrorHandler(DeserializationError, OpenAIError, OSError, ValueError):
        rich_struct.log.configure()
        asyncio.run(_run_async(argv))


if __name__ == "__main__":
    main()
