from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from mini_rag.errors import ComparisonMismatchError, RunMismatchDetail
from mini_rag.evaluation_artifacts import EvaluationRun
from mini_rag.models import (
    AnswerEvaluationIngestParameters,
    AnswerEvaluationRecord,
    HaystackEvaluationDetails,
    Question,
)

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
    mismatches: list[RunMismatchDetail] = []

    expected_answerable = sum(question.answerable for question in questions)

    for run_name, run_results in (("reference", reference), ("candidate", candidate)):
        mismatches.extend(_question_mismatches(run_name, run_results.records, questions))

        if run_results.summary.counts.answerable != expected_answerable:
            mismatches.append(
                RunMismatchDetail(
                    run_name,
                    "answerable count in the summary differs from the question dataset",
                    expected_answerable,
                    run_results.summary.counts.answerable,
                )
            )
        if run_results.summary.configuration.dataset_sha256 != dataset_sha256:
            mismatches.append(
                RunMismatchDetail(
                    run_name,
                    "dataset SHA256 in the summary differs from the input file",
                    dataset_sha256,
                    run_results.summary.configuration.dataset_sha256,
                )
            )

    mismatches.extend(_configuration_mismatches(reference, candidate))

    if reference.summary.haystack is not None:
        mismatches.append(
            RunMismatchDetail(
                "reference",
                "unexpected haystack section in the plain Python summary",
                None,
                "present",
            )
        )
    haystack = candidate.summary.haystack
    if haystack is None:
        mismatches.append(
            RunMismatchDetail(
                "candidate",
                "missing haystack section in the candidate summary",
                "present",
                None,
            )
        )

    if mismatches:
        raise ComparisonMismatchError(mismatches)

    assert haystack is not None
    return _notes(haystack)


def _question_mismatches(
    run: str, records: Sequence[AnswerEvaluationRecord], questions: Sequence[Question]
) -> list[RunMismatchDetail]:
    mismatches: list[RunMismatchDetail] = []
    questions_by_id = {question.id: question for question in questions}
    records_by_id = {record.id: record for record in records}

    for question in questions:
        if question.id not in records_by_id:
            mismatches.append(RunMismatchDetail(run, "missing id", question.id, None))
    for record in records:
        if record.id not in questions_by_id:
            mismatches.append(RunMismatchDetail(run, "extra id", None, record.id))

    # Compare only IDs present on both sides, so a gap does not shift the order.
    expected_order = [question.id for question in questions if question.id in records_by_id]
    actual_order = [record.id for record in records if record.id in questions_by_id]
    for expected_id, actual_id in zip(expected_order, actual_order, strict=False):
        if expected_id != actual_id:
            mismatches.append(RunMismatchDetail(run, "order mismatch", expected_id, actual_id))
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
                    RunMismatchDetail(
                        run,
                        f"question {question.id!r}: '{field}' differs from the dataset",
                        expected_value,
                        actual_value,
                    )
                )

    return mismatches


def _configuration_mismatches(
    reference: EvaluationRun, candidate: EvaluationRun
) -> list[RunMismatchDetail]:
    mismatches: list[RunMismatchDetail] = []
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
            RunMismatchDetail(
                "candidate",
                f"configuration field '{field}' differs from the reference",
                expected_value,
                actual_value,
            )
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


@dataclass(frozen=True)
class RateMetricResult:
    population: str
    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        if self.denominator == 0:
            return None

        return float(self.numerator) / float(self.denominator)


@dataclass(frozen=True)
class PercentileMetricResult:
    population: str
    sample_size: int
    percentile: int
    value: float | None


type MetricResult = RateMetricResult | PercentileMetricResult


@dataclass(frozen=True)
class MetricComparison:
    name: str
    reference: MetricResult
    candidate: MetricResult
    absolute_difference: float | None
    question_ids_with_different_outcomes: list[str]


@dataclass(frozen=True)
class ComparisonData:
    metrics: list[MetricComparison]
    percentile_method: str
    reference_error_latencies: dict[str, float]
    candidate_error_latencies: dict[str, float]


def abs_diff(x: float | None, y: float | None) -> float | None:
    if x is None or y is None:
        return None

    return abs(x - y)


def validate_retrieved_chunk_ids(
    reference: EvaluationRun, candidate: EvaluationRun, document_by_chunk: Mapping[str, str]
) -> None:

    def validate(run_name: str, records: Sequence[AnswerEvaluationRecord]) -> None:
        for r in records:
            if r.retrieved_chunk_ids is not None:
                for chunk_id in r.retrieved_chunk_ids:
                    if chunk_id not in document_by_chunk:
                        raise ValueError(f"[{run_name}] {r.id}: Unknown chunk ID '{chunk_id}'")

    validate("reference", reference.records)
    validate("candidate", candidate.records)


def _linear_percentile(samples: Sequence[float], percentile: int) -> float | None:
    if not samples:
        return None

    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * (percentile / 100)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = position - lower_index
    return ordered[lower_index] + (ordered[upper_index] - ordered[lower_index]) * fraction


def compute_metrics(
    reference: EvaluationRun,
    candidate: EvaluationRun,
    questions: Sequence[Question],
    document_by_chunk: Mapping[str, str],
) -> ComparisonData:
    validate_retrieved_chunk_ids(reference, candidate, document_by_chunk)

    def get_metric_comparison(
        name: str,
        population: str,
        space: list[tuple[Question, AnswerEvaluationRecord, AnswerEvaluationRecord]],
        outcome: Callable[[Question, AnswerEvaluationRecord], bool | None],
    ) -> MetricComparison:
        reference_count = candidate_count = 0
        reference_total = candidate_total = 0
        diff_outcomes: list[str] = []
        for q, ref_ans, can_ans in space:
            ref_outcome = outcome(q, ref_ans)
            can_outcome = outcome(q, can_ans)
            reference_total += ref_outcome is not None
            candidate_total += can_outcome is not None
            reference_count += ref_outcome is True
            candidate_count += can_outcome is True
            if ref_outcome != can_outcome:
                diff_outcomes.append(q.id)

        ref_metric = RateMetricResult(population, reference_count, reference_total)
        can_metric = RateMetricResult(population, candidate_count, candidate_total)

        return MetricComparison(
            name,
            ref_metric,
            can_metric,
            abs_diff(ref_metric.value, can_metric.value),
            diff_outcomes,
        )

    ref_records = [next(r for r in reference.records if r.id == q.id) for q in questions]
    can_records = [next(c for c in candidate.records if c.id == q.id) for q in questions]

    all_space = [(q, r, c) for q, r, c in zip(questions, ref_records, can_records)]

    answerable_space = [(q, r, c) for q, r, c in all_space if q.answerable]
    unanswerable_space = [(q, r, c) for q, r, c in all_space if not q.answerable]

    retrieval_coverage_metric_comp = get_metric_comparison(
        "retrieval_coverage",
        "answerable",
        answerable_space,
        lambda _q, record: record.retrieved_chunk_ids is not None,
    )

    def expected_document_hit(question: Question, record: AnswerEvaluationRecord) -> bool | None:
        retrieved = record.retrieved_chunk_ids
        if retrieved is None:
            return None
        return any(
            document_by_chunk[chunk_id] in question.expected_documents for chunk_id in retrieved[:5]
        )

    expected_document_hit_at_5_comp = get_metric_comparison(
        "expected_document_hit_at_5",
        "observed_retrieval",
        answerable_space,
        expected_document_hit,
    )

    citation_hit_comp = get_metric_comparison(
        "citation_hit",
        "answerable",
        answerable_space,
        lambda _, a: a.error is None and a.cites_expected_document is True,
    )

    execution_error_comp = get_metric_comparison(
        "execution_error", "all", all_space, lambda _, a: a.error is not None
    )

    invalid_citation_comp = get_metric_comparison(
        "invalid_citation", "all", all_space, lambda _, a: a.error == "invalid_citation"
    )

    false_refusal_comp = get_metric_comparison(
        "false_refusal",
        "answerable",
        answerable_space,
        lambda _, a: a.error is None and a.insufficient_evidence is True,
    )

    unanswerable_refusal_comp = get_metric_comparison(
        "unanswerable_refusal",
        "unanswerable",
        unanswerable_space,
        lambda _, a: a.error is None and a.insufficient_evidence is True,
    )

    def get_latency_comparison(percentile: int) -> MetricComparison:
        reference_samples = [
            record.latency_s for record in reference.records if record.error is None
        ]
        candidate_samples = [
            record.latency_s for record in candidate.records if record.error is None
        ]
        reference_value = _linear_percentile(reference_samples, percentile)
        candidate_value = _linear_percentile(candidate_samples, percentile)
        reference_metric = PercentileMetricResult(
            population="successful",
            sample_size=len(reference_samples),
            percentile=percentile,
            value=reference_value,
        )
        candidate_metric = PercentileMetricResult(
            population="successful",
            sample_size=len(candidate_samples),
            percentile=percentile,
            value=candidate_value,
        )
        return MetricComparison(
            name=f"latency_p{percentile}_s",
            reference=reference_metric,
            candidate=candidate_metric,
            absolute_difference=abs_diff(reference_value, candidate_value),
            question_ids_with_different_outcomes=[],
        )

    metric_comparisons: list[MetricComparison] = [
        retrieval_coverage_metric_comp,
        expected_document_hit_at_5_comp,
        citation_hit_comp,
        execution_error_comp,
        invalid_citation_comp,
        false_refusal_comp,
        unanswerable_refusal_comp,
        get_latency_comparison(50),
        get_latency_comparison(95),
    ]

    return ComparisonData(
        metric_comparisons,
        "linear",
        {r.id: r.latency_s for r in reference.records if r.error is not None},
        {r.id: r.latency_s for r in candidate.records if r.error is not None},
    )
