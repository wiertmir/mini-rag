from collections.abc import Sequence
from typing import Literal

import rich_struct.log
from pydantic import BaseModel, ConfigDict

from mini_rag.errors import ComparisonMismatchError, MismatchDetail
from mini_rag.evaluation_artifacts import EvaluationRun
from mini_rag.models import (
    AnswerEvaluationIngestParameters,
    AnswerEvaluationRecord,
    HaystackEvaluationDetails,
    Question,
)

logger = rich_struct.log.get_logger()

NOT_RECORDED = "not recorded"

# Question fields copied into every AnswerEvaluationRecord.
_COPIED_QUESTION_FIELDS = ("question", "type", "reference_answer", "expected_documents")

# Configuration fields that must be identical in both runs.
_CONFIGURATION_FIELDS = (
    "answer_model",
    "embedding_model",
    "top_k",
    "prompt_sha256",
    "chunks_sha256",
    "ingest_parameters",
    "concurrency",
)


class ComparisonNote(BaseModel):
    """One difference between two comparable runs that the report must disclose."""

    model_config = ConfigDict(extra="forbid")

    field: str
    kind: Literal["allowed", "unverified"]
    reference: str
    candidate: str
    reason: str


def check_comparable(
    reference: EvaluationRun,
    candidate: EvaluationRun,
    questions: Sequence[Question],
    dataset_sha256: str,
) -> list[ComparisonNote]:
    """Check that two loaded runs answer the same questions in the same experiment.

    Raises one ``ComparisonMismatchError`` that lists every mismatch. Otherwise
    returns the notes about deliberate or unverifiable differences.
    """
    mismatches: list[MismatchDetail] = []

    expected_answerable = sum(question.answerable for question in questions)
    for role, run in (("reference", reference), ("candidate", candidate)):
        mismatches.extend(_question_mismatches(role, run.records, questions))
        if run.summary.counts.answerable != expected_answerable:
            mismatches.append(
                MismatchDetail(
                    f"{role}.summary.counts.answerable",
                    expected_answerable,
                    run.summary.counts.answerable,
                )
            )
        if run.summary.configuration.dataset_sha256 != dataset_sha256:
            mismatches.append(
                MismatchDetail(
                    f"{role}.summary.configuration.dataset_sha256",
                    dataset_sha256,
                    run.summary.configuration.dataset_sha256,
                )
            )

    mismatches.extend(_configuration_mismatches(reference, candidate))

    if reference.summary.haystack is not None:
        mismatches.append(MismatchDetail("reference.summary.haystack", None, "present"))
    haystack = candidate.summary.haystack
    if haystack is None:
        mismatches.append(MismatchDetail("candidate.summary.haystack", "present", None))

    if mismatches:
        error = ComparisonMismatchError(mismatches)
        logger.error("{} and {}: {}", reference.output_dir, candidate.output_dir, error)
        raise error

    assert haystack is not None
    return _notes(haystack)


def _question_mismatches(
    role: str, records: Sequence[AnswerEvaluationRecord], questions: Sequence[Question]
) -> list[MismatchDetail]:
    mismatches: list[MismatchDetail] = []
    questions_by_id = {question.id: question for question in questions}
    records_by_id = {record.id: record for record in records}

    for question in questions:
        if question.id not in records_by_id:
            mismatches.append(MismatchDetail(f"{role}.missing", question.id, None))
    for record in records:
        if record.id not in questions_by_id:
            mismatches.append(MismatchDetail(f"{role}.extra", None, record.id))

    # Compare only IDs present on both sides, so a gap does not shift the order.
    expected_order = [question.id for question in questions if question.id in records_by_id]
    actual_order = [record.id for record in records if record.id in questions_by_id]
    for expected_id, actual_id in zip(expected_order, actual_order, strict=False):
        if expected_id != actual_id:
            mismatches.append(MismatchDetail(f"{role}.order", expected_id, actual_id))
            break

    for question in questions:
        shared_record = records_by_id.get(question.id)
        if shared_record is None:
            continue
        for field in _COPIED_QUESTION_FIELDS:
            expected_value = getattr(question, field)
            actual_value = getattr(shared_record, field)
            if expected_value != actual_value:
                mismatches.append(
                    MismatchDetail(
                        f"{role}.records[id={question.id}].{field}", expected_value, actual_value
                    )
                )

    return mismatches


def _configuration_mismatches(
    reference: EvaluationRun, candidate: EvaluationRun
) -> list[MismatchDetail]:
    mismatches: list[MismatchDetail] = []
    reference_configuration = reference.summary.configuration
    candidate_configuration = candidate.summary.configuration

    for field in _CONFIGURATION_FIELDS:
        expected_value = getattr(reference_configuration, field)
        actual_value = getattr(candidate_configuration, field)
        if expected_value == actual_value:
            continue
        if isinstance(expected_value, AnswerEvaluationIngestParameters):
            expected_value, actual_value = _differing_values(expected_value, actual_value)
        mismatches.append(
            MismatchDetail(f"candidate.summary.configuration.{field}", expected_value, actual_value)
        )

    return mismatches


def _differing_values(
    expected: AnswerEvaluationIngestParameters, actual: AnswerEvaluationIngestParameters
) -> tuple[dict[str, object], dict[str, object]]:
    """Keep only the nested fields that differ, so long settings stay readable."""
    expected_values = expected.model_dump()
    actual_values = actual.model_dump()
    differing = [name for name in expected_values if expected_values[name] != actual_values[name]]
    return (
        {name: expected_values[name] for name in differing},
        {name: actual_values[name] for name in differing},
    )


def _notes(haystack: HaystackEvaluationDetails) -> list[ComparisonNote]:
    notes = [
        ComparisonNote(
            field="backend",
            kind="allowed",
            reference="plain-python",
            candidate=f"haystack {haystack.haystack_version}",
            reason="The comparison measures the plain Python and Haystack backends.",
        )
    ]
    if haystack.min_best_score is not None:
        notes.append(
            ComparisonNote(
                field="min_best_score",
                kind="allowed",
                reference=NOT_RECORDED,
                candidate=str(haystack.min_best_score),
                reason=(
                    "The candidate refuses when the best retrieval score is below this "
                    "threshold. The reference has no evidence threshold."
                ),
            )
        )
    notes.append(
        ComparisonNote(
            field="embeddings_sha256",
            kind="unverified",
            reference=NOT_RECORDED,
            candidate=haystack.embeddings_sha256,
            reason=(
                "The reference summary does not record a vector hash, so the guard cannot "
                "prove that both runs used the same embeddings."
            ),
        )
    )
    return notes
