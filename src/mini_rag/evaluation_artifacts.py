from pathlib import Path

import aiofiles
import rich_struct.log
from pydantic import BaseModel, ConfigDict

from mini_rag.errors import InputContentError
from mini_rag.models import AnswerEvaluationRecord, AnswerEvaluationSummary

logger = rich_struct.log.get_logger()

RECORDS_FILE_NAME = "baseline.jsonl"
SUMMARY_FILE_NAME = "baseline_summary.json"


class EvaluationRun(BaseModel):
    """One loaded and validated evaluation run."""

    model_config = ConfigDict(extra="forbid")

    output_dir: Path
    records: list[AnswerEvaluationRecord]
    summary: AnswerEvaluationSummary


async def load_evaluation_run_async(output_dir: Path) -> EvaluationRun:
    """Load one saved run and check that its summary counts match its records.

    Missing files raise ``FileNotFoundError``. Invalid JSON, records or summary raise
    Pydantic ``ValidationError``. Inconsistent content raises ``InputContentError``.
    """
    records_path = output_dir / RECORDS_FILE_NAME
    logger.info("Reading evaluation records from {}", records_path)
    async with aiofiles.open(records_path, mode="r", encoding="utf-8") as records_file:
        # Each line keeps its own newline, so a blank line fails validation as invalid JSON.
        records = [AnswerEvaluationRecord.model_validate_json(line) async for line in records_file]

    summary_path = output_dir / SUMMARY_FILE_NAME
    logger.info("Reading evaluation summary from {}", summary_path)
    async with aiofiles.open(summary_path, mode="r", encoding="utf-8") as summary_file:
        summary = AnswerEvaluationSummary.model_validate_json(await summary_file.read())

    _verify_record_ids_are_unique(output_dir, records)
    _verify_counts(output_dir, records, summary)

    return EvaluationRun(output_dir=output_dir, records=records, summary=summary)


def _verify_record_ids_are_unique(output_dir: Path, records: list[AnswerEvaluationRecord]) -> None:
    seen_ids: set[str] = set()
    for record in records:
        if record.id in seen_ids:
            raise InputContentError(
                f"{output_dir}: duplicate record id '{record.id}' in {RECORDS_FILE_NAME}"
            )
        seen_ids.add(record.id)


def _verify_counts(
    output_dir: Path, records: list[AnswerEvaluationRecord], summary: AnswerEvaluationSummary
) -> None:
    counts = summary.counts
    checks = [
        ("counts.records", counts.records, len(records)),
        ("counts.errors", counts.errors, sum(r.error is not None for r in records)),
        (
            "counts.invalid_citation",
            counts.invalid_citation,
            sum(r.error == "invalid_citation" for r in records),
        ),
        ("counts.refusals", counts.refusals, sum(r.insufficient_evidence is True for r in records)),
        (
            "counts.answerable_citation_hits",
            counts.answerable_citation_hits,
            sum(r.cites_expected_document is True for r in records),
        ),
    ]
    for name, summary_count, record_count in checks:
        if summary_count != record_count:
            raise InputContentError(
                f"{output_dir}: {name} in {SUMMARY_FILE_NAME} is {summary_count}, "
                f"but {RECORDS_FILE_NAME} has {record_count}"
            )
