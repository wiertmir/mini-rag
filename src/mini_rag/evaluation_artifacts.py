from collections import Counter
from pathlib import Path

import aiofiles
import rich_struct.log
from pydantic import BaseModel, ConfigDict

from mini_rag.errors import (
    InputContentError,
    ManifestError,
)
from mini_rag.models import AnswerEvaluationRecord, AnswerEvaluationSummary

logger = rich_struct.log.get_logger()


class EvaluationRun(BaseModel):
    """One loaded and validated run"""

    model_config = ConfigDict(extra="forbid")

    output_dir: Path
    records: list[AnswerEvaluationRecord]
    summary: AnswerEvaluationSummary


async def load_evaluation_run_async(output_dir: Path) -> EvaluationRun:
    baseline_path = output_dir / "baseline.jsonl"
    logger.info("Reading baseline records from file {}", baseline_path)
    async with aiofiles.open(baseline_path, mode="r", encoding="utf-8") as baseline_file:
        records = [AnswerEvaluationRecord.model_validate_json(line) async for line in baseline_file]

    summary_path = output_dir / "baseline_summary.json"
    logger.info("Reading baseline summary from file {}", summary_path)
    async with aiofiles.open(summary_path, mode="r", encoding="utf-8") as summary_file:
        summary_json = await summary_file.read()
        summary = AnswerEvaluationSummary.model_validate_json(summary_json)

    record_id_counter = Counter(rec.id for rec in records)
    duplicate_id = next((k for k, v in record_id_counter.items()), None)
    if duplicate_id is not None:
        raise InputContentError(f"{baseline_path}: Question ids are not unique: '{duplicate_id}'")

    manifest_counts = summary.counts

    def verify_counts(count_type: str, manifest_count: int, record_count: int):
        if manifest_count != record_count:
            raise ManifestError(
                f"Manifest file '{summary_path}' {count_type} count doesn't match actual records in {baseline_path}"
            )

    verify_counts("records", manifest_counts.records, len(records))
    verify_counts("errors", manifest_counts.errors, sum(r.error is not None for r in records))
    verify_counts(
        "invalid citation",
        manifest_counts.invalid_citation,
        sum(r.error == "invalid_citation" for r in records),
    )
    verify_counts(
        "refusals", manifest_counts.refusals, sum(r.insufficient_evidence is True for r in records)
    )
    verify_counts(
        "answerable citation hits",
        manifest_counts.answerable_citation_hits,
        sum(r.cites_expected_document is True for r in records),
    )

    return EvaluationRun(output_dir=output_dir, records=records, summary=summary)
