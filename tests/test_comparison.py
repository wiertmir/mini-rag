import json
import os
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping
from html import unescape
from pathlib import Path

import pytest

from mini_rag.comparison import (
    ComparisonData,
    PercentileMetricResult,
    RateMetricResult,
    check_comparable,
    compute_metrics,
    render_comparison_report,
    validate_retrieved_chunk_ids,
)
from mini_rag.errors import ComparisonMismatchError
from mini_rag.evaluation_artifacts import EvaluationRun
from mini_rag.hashing import calculate_file_sha
from mini_rag.models import (
    AnswerEvaluationRecord,
    AnswerEvaluationSummary,
    Chunk,
    Question,
    QuestionType,
)

SOURCE = "Q01 Q02 Q03 Q04"
DATASET = "a" * 64


def _question(qid: str) -> Question:
    # Keep counts.answerable stable across membership changes.
    answerable = qid in {"Q01", "Q03"}
    return Question.model_validate(
        {
            "id": qid,
            "question": f"What is {qid}?",
            "reference_answer": f"Answer for {qid}",
            "type": "simple" if answerable else "unanswerable",
            "answerable": answerable,
            "expected_documents": [f"{qid}.pdf" if answerable else "NONE"],
            "review_status": "draft_not_page_verified",
        }
    )


def _run(directory: Path, ids: str) -> EvaluationRun:
    questions = [_question(i) for i in ids.split()]
    records = [
        AnswerEvaluationRecord.model_validate(
            {
                **q.model_dump(exclude={"answerable", "review_status"}),
                "latency_s": 0.1,
                "insufficient_evidence": not q.answerable,
                "answer": q.reference_answer if q.answerable else None,
            }
        )
        for q in questions
    ]
    summary = AnswerEvaluationSummary.model_validate(
        {
            "configuration": {
                "answer_model": "answer",
                "embedding_model": "embed",
                "top_k": 3,
                "chunks_sha256": "b" * 64,
                "dataset_sha256": DATASET,
                "prompt_sha256": "c" * 64,
                "ingest_parameters": {
                    "tokenizer": "cl100k_base",
                    "strategy": "fixed",
                    "chunk_size": 256,
                    "chunk_overlap": 32,
                    "min_chunk_tokens": 10,
                    "skip_patterns": [],
                    "box_pattern": None,
                },
            },
            "counts": {
                "records": len(records),
                "errors": 0,
                "refusals": sum(not q.answerable for q in questions),
                "invalid_citation": 0,
                "answerable": sum(q.answerable for q in questions),
                "answerable_citation_hits": 0,
            },
            "latency_s": {"mean": 0.1, "max": 0.1},
            "haystack": {
                "backend": "haystack",
                "haystack_version": "2.0.0",
                "embeddings_sha256": "d" * 64,
                "store_sha256": "e" * 64,
                "min_best_score": None,
            }
            if directory.name == "candidate"
            else None,
        }
    )
    directory.mkdir()
    (directory / "baseline.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8"
    )
    (directory / "baseline_summary.json").write_text(summary.model_dump_json(), encoding="utf-8")
    return EvaluationRun(output_dir=directory, records=records, summary=summary)


def _with_configuration(run: EvaluationRun, **updates: object) -> EvaluationRun:
    configuration = run.summary.configuration.model_copy(update=updates)
    summary = run.summary.model_copy(update={"configuration": configuration})
    return run.model_copy(update={"summary": summary})


def _with_record(run: EvaluationRun, record_id: str, **updates: object) -> EvaluationRun:
    records = [
        record.model_copy(update=updates) if record.id == record_id else record
        for record in run.records
    ]
    return run.model_copy(update={"records": records})


def _mismatches(
    tmp_path: Path, *, source: str = SOURCE, reference: str = SOURCE, candidate: str = SOURCE
) -> Counter[str]:
    reference_run = _run(tmp_path / "reference", reference)
    candidate_run = _run(tmp_path / "candidate", candidate)
    questions = [_question(i) for i in source.split()]

    with pytest.raises(ComparisonMismatchError) as exc:
        check_comparable(reference_run, candidate_run, questions, DATASET)

    return Counter(str(exc.value).splitlines()[1:])


def _assert_issue(message: str, role: str, *terms: str) -> None:
    labels = [
        line.partition(" -> ")[0] for line in message.splitlines() if line.startswith(f"[{role}] ")
    ]
    matches = [label for label in labels if all(term in label for term in terms)]
    assert len(matches) == 1, (role, terms, labels)


def test_5b_reference_gap_without_order_error(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q04")
    assert errors == Counter(["[reference] missing id -> expected: 'Q02', got: None"])


def test_5b_reference_equal_length_replacement(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q09 Q03 Q04")
    assert errors == Counter(
        [
            "[reference] extra id -> expected: None, got: 'Q09'",
            "[reference] missing id -> expected: 'Q02', got: None",
        ]
    )


def test_5b_reference_first_order_difference(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q02 Q04")
    assert errors == Counter(["[reference] order mismatch -> expected: 'Q02', got: 'Q03'"])


def test_5b_reference_missing_extra_and_reordered_common_ids(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q04 Q03 Q09")
    assert errors == Counter(
        [
            "[reference] extra id -> expected: None, got: 'Q09'",
            "[reference] missing id -> expected: 'Q02', got: None",
            "[reference] order mismatch -> expected: 'Q03', got: 'Q04'",
        ]
    )


def test_5b_candidate_gap_without_order_error(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q01 Q03 Q04")
    assert errors == Counter(["[candidate] missing id -> expected: 'Q02', got: None"])


def test_5b_candidate_equal_length_replacement(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q01 Q09 Q03 Q04")
    assert errors == Counter(
        [
            "[candidate] extra id -> expected: None, got: 'Q09'",
            "[candidate] missing id -> expected: 'Q02', got: None",
        ]
    )


def test_5b_candidate_first_order_difference(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q01 Q03 Q02 Q04")
    assert errors == Counter(["[candidate] order mismatch -> expected: 'Q02', got: 'Q03'"])


def test_5b_candidate_missing_extra_and_reordered_common_ids(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q01 Q04 Q03 Q09")
    assert errors == Counter(
        [
            "[candidate] extra id -> expected: None, got: 'Q09'",
            "[candidate] missing id -> expected: 'Q02', got: None",
            "[candidate] order mismatch -> expected: 'Q03', got: 'Q04'",
        ]
    )


def test_5b_both_runs_gap_without_order_error(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q04", candidate="Q01 Q03 Q04")
    assert errors == Counter(
        [
            "[candidate] missing id -> expected: 'Q02', got: None",
            "[reference] missing id -> expected: 'Q02', got: None",
        ]
    )


def test_5b_both_runs_equal_length_replacement(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q09 Q03 Q04", candidate="Q01 Q09 Q03 Q04")
    assert errors == Counter(
        [
            "[candidate] extra id -> expected: None, got: 'Q09'",
            "[candidate] missing id -> expected: 'Q02', got: None",
            "[reference] extra id -> expected: None, got: 'Q09'",
            "[reference] missing id -> expected: 'Q02', got: None",
        ]
    )


def test_5b_both_runs_first_order_difference(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q02 Q04", candidate="Q01 Q03 Q02 Q04")
    assert errors == Counter(
        [
            "[candidate] order mismatch -> expected: 'Q02', got: 'Q03'",
            "[reference] order mismatch -> expected: 'Q02', got: 'Q03'",
        ]
    )


def test_5b_both_runs_missing_extra_and_reordered_common_ids(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q04 Q03 Q09", candidate="Q01 Q04 Q03 Q09")
    assert errors == Counter(
        [
            "[candidate] extra id -> expected: None, got: 'Q09'",
            "[candidate] missing id -> expected: 'Q02', got: None",
            "[candidate] order mismatch -> expected: 'Q03', got: 'Q04'",
            "[reference] extra id -> expected: None, got: 'Q09'",
            "[reference] missing id -> expected: 'Q02', got: None",
            "[reference] order mismatch -> expected: 'Q03', got: 'Q04'",
        ]
    )


def test_5b_reports_each_missing_id_once(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03")
    assert errors == Counter(
        [
            "[reference] missing id -> expected: 'Q02', got: None",
            "[reference] missing id -> expected: 'Q04', got: None",
        ]
    )


def test_5b_reports_each_extra_id_once(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q08 Q01 Q02 Q09 Q03 Q04")
    assert errors == Counter(
        [
            "[candidate] extra id -> expected: None, got: 'Q08'",
            "[candidate] extra id -> expected: None, got: 'Q09'",
        ]
    )


def test_5b_runs_have_different_errors(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q04", candidate="Q01 Q03 Q02 Q04")
    assert errors == Counter(
        [
            "[candidate] order mismatch -> expected: 'Q02', got: 'Q03'",
            "[reference] missing id -> expected: 'Q02', got: None",
        ]
    )


@pytest.mark.parametrize("source", ["Q04 Q03 Q02 Q01", "Q03 Q01 Q04 Q02"])
def test_5b_accepts_matching_unsorted_ids(tmp_path: Path, source: str) -> None:
    reference = _run(tmp_path / "reference", source)
    candidate = _run(tmp_path / "candidate", source)
    questions = [_question(i) for i in source.split()]
    check_comparable(reference, candidate, questions, DATASET)


def test_5b_uses_source_order_not_sorted_order(tmp_path: Path) -> None:
    errors = _mismatches(
        tmp_path, source="Q03 Q01 Q04 Q02", reference="Q03 Q01 Q04 Q02", candidate="Q01 Q02 Q03 Q04"
    )
    assert errors == Counter(["[candidate] order mismatch -> expected: 'Q03', got: 'Q01'"])


def test_matching_runs_return_only_required_notes_in_order(tmp_path: Path) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _run(tmp_path / "candidate", SOURCE)

    notes = check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    assert [(note.field, note.kind) for note in notes] == [
        ("backend", "allowed"),
        ("embeddings_sha256", "unverified"),
    ]
    assert [(note.reference, note.candidate) for note in notes] == [
        ("plain-python", "haystack 2.0.0"),
        ("not recorded", "d" * 64),
    ]
    assert all(note.reason.strip() for note in notes)


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("answer_model", "other-answer"),
        ("embedding_model", "other-embedding"),
        ("top_k", 4),
        ("prompt_sha256", "f" * 64),
        ("chunks_sha256", "f" * 64),
        ("concurrency", 2),
    ],
)
def test_configuration_mismatch_names_field_and_both_values(
    tmp_path: Path, field: str, changed: object
) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _with_configuration(_run(tmp_path / "candidate", SOURCE), **{field: changed})

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    message = str(error.value)
    _assert_issue(message, "candidate", field)
    assert str(getattr(reference.summary.configuration, field)) in message
    assert str(changed) in message


def test_ingest_parameters_difference_is_one_configuration_mismatch(tmp_path: Path) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    ingest = reference.summary.configuration.ingest_parameters.model_copy(
        update={"skip_patterns": ["^new"]}
    )
    candidate = _with_configuration(_run(tmp_path / "candidate", SOURCE), ingest_parameters=ingest)

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    message = str(error.value)
    _assert_issue(message, "candidate", "ingest_parameters")
    assert len(message.splitlines()) == 2
    assert "skip_patterns" in message
    assert "^new" in message


@pytest.mark.parametrize("role", ["reference", "candidate"])
def test_each_run_dataset_hash_is_checked_against_argument(tmp_path: Path, role: str) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _run(tmp_path / "candidate", SOURCE)
    if role == "reference":
        reference = _with_configuration(reference, dataset_sha256="f" * 64)
    else:
        candidate = _with_configuration(candidate, dataset_sha256="f" * 64)

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    _assert_issue(str(error.value), role, "dataset SHA256")
    assert "f" * 64 in str(error.value)
    assert DATASET in str(error.value)


def test_both_dataset_hashes_are_compared_directly_to_argument(tmp_path: Path) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _run(tmp_path / "candidate", SOURCE)
    different_dataset_hash = "f" * 64

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(
            reference,
            candidate,
            [_question(i) for i in SOURCE.split()],
            different_dataset_hash,
        )

    message = str(error.value)
    _assert_issue(message, "reference", "dataset SHA256")
    _assert_issue(message, "candidate", "dataset SHA256")
    assert DATASET in message
    assert different_dataset_hash in message


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("question", "A different question"),
        ("type", QuestionType.DEFINITION),
        ("reference_answer", "A different reference answer"),
        ("expected_documents", ["other.pdf"]),
    ],
)
def test_copied_question_fields_are_checked_by_id(
    tmp_path: Path, field: str, changed: object
) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _with_record(_run(tmp_path / "candidate", SOURCE), "Q01", **{field: changed})

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    message = str(error.value)
    _assert_issue(message, "candidate", "Q01", field)
    assert str(getattr(reference.records[0], field)) in message
    assert str(changed) in message


def test_both_runs_are_checked_against_source_question_content(tmp_path: Path) -> None:
    reference = _with_record(_run(tmp_path / "reference", SOURCE), "Q01", question="wrong")
    candidate = _with_record(_run(tmp_path / "candidate", SOURCE), "Q01", question="wrong")

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    message = str(error.value)
    _assert_issue(message, "reference", "Q01", "question")
    _assert_issue(message, "candidate", "Q01", "question")
    assert "What is Q01?" in message
    assert "wrong" in message


def test_missing_extra_order_and_shared_content_mismatches_are_independent(
    tmp_path: Path,
) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _with_record(
        _run(tmp_path / "candidate", "Q01 Q04 Q03 Q09"), "Q03", question="wrong"
    )

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    message = str(error.value)
    assert len(message.splitlines()) == 5
    assert "[candidate] missing id -> expected: 'Q02', got: None" in message
    assert "[candidate] extra id -> expected: None, got: 'Q09'" in message
    assert "[candidate] order mismatch -> expected: 'Q03', got: 'Q04'" in message
    _assert_issue(message, "candidate", "Q03", "question")


def test_answerable_count_is_checked_against_all_source_questions(tmp_path: Path) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _run(tmp_path / "candidate", SOURCE)
    counts = candidate.summary.counts.model_copy(update={"answerable": 1})
    candidate = candidate.model_copy(
        update={"summary": candidate.summary.model_copy(update={"counts": counts})}
    )

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    message = str(error.value)
    _assert_issue(message, "candidate", "answerable")
    assert "2" in message and "1" in message


def test_multiple_mismatches_are_reported_together(tmp_path: Path) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _with_configuration(
        _with_record(_run(tmp_path / "candidate", SOURCE), "Q01", question="wrong"),
        answer_model="other-answer",
    )

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    message = str(error.value)
    _assert_issue(message, "candidate", "Q01", "question")
    _assert_issue(message, "candidate", "answer_model")
    assert "What is Q01?" in message and "wrong" in message
    assert "answer" in message and "other-answer" in message


def test_candidate_threshold_is_an_allowed_note(tmp_path: Path) -> None:
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _run(tmp_path / "candidate", SOURCE)
    assert candidate.summary.haystack is not None
    haystack = candidate.summary.haystack.model_copy(update={"min_best_score": 0.25})
    candidate = candidate.model_copy(
        update={"summary": candidate.summary.model_copy(update={"haystack": haystack})}
    )

    notes = check_comparable(reference, candidate, [_question(i) for i in SOURCE.split()], DATASET)

    assert [note.field for note in notes] == [
        "backend",
        "min_best_score",
        "embeddings_sha256",
    ]
    threshold = notes[1]
    assert threshold.kind == "allowed"
    assert threshold.reference == "not recorded"
    assert threshold.candidate == "0.25"
    assert threshold.reason.strip()


def test_swapped_backend_roles_fail(tmp_path: Path) -> None:
    haystack_reference = _run(tmp_path / "candidate", SOURCE)
    plain_candidate = _run(tmp_path / "reference", SOURCE)

    with pytest.raises(ComparisonMismatchError) as swapped:
        check_comparable(
            haystack_reference,
            plain_candidate,
            [_question(i) for i in SOURCE.split()],
            DATASET,
        )
    _assert_issue(str(swapped.value), "reference", "haystack")
    _assert_issue(str(swapped.value), "candidate", "haystack")


def test_missing_candidate_details_fail(tmp_path: Path) -> None:
    haystack_reference = _run(tmp_path / "candidate", SOURCE)
    proper_reference = _run(tmp_path / "plain", SOURCE)
    summary = haystack_reference.summary.model_copy(update={"haystack": None})
    missing_haystack = haystack_reference.model_copy(
        update={
            "output_dir": tmp_path / "candidate-without-haystack",
            "summary": summary,
        }
    )
    with pytest.raises(ComparisonMismatchError) as missing:
        check_comparable(
            proper_reference,
            missing_haystack,
            [_question(i) for i in SOURCE.split()],
            DATASET,
        )
    _assert_issue(str(missing.value), "candidate", "haystack")


def test_newline_only_dataset_change_changes_the_required_hash(tmp_path: Path) -> None:
    questions = [_question(i) for i in SOURCE.split()]
    lf_path = tmp_path / "questions-lf.jsonl"
    crlf_path = tmp_path / "questions-crlf.jsonl"
    lf_path.write_bytes(
        "".join(question.model_dump_json() + "\n" for question in questions).encode()
    )
    crlf_path.write_bytes(lf_path.read_bytes().replace(b"\n", b"\r\n"))
    lf_hash = calculate_file_sha(lf_path)
    crlf_hash = calculate_file_sha(crlf_path)
    assert lf_hash != crlf_hash

    reference = _with_configuration(_run(tmp_path / "reference", SOURCE), dataset_sha256=lf_hash)
    candidate = _with_configuration(_run(tmp_path / "candidate", SOURCE), dataset_sha256=lf_hash)
    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, questions, crlf_hash)

    message = str(error.value)
    _assert_issue(message, "reference", "dataset SHA256")
    _assert_issue(message, "candidate", "dataset SHA256")
    assert lf_hash in message and crlf_hash in message


def test_expected_document_order_is_compared_as_a_complete_field(tmp_path: Path) -> None:
    questions = [_question(i) for i in SOURCE.split()]
    questions[0] = questions[0].model_copy(update={"expected_documents": ["A", "B"]})
    reference = _run(tmp_path / "reference", SOURCE)
    candidate = _run(tmp_path / "candidate", SOURCE)
    reference = _with_record(reference, "Q01", expected_documents=["A", "B"])
    candidate = _with_record(candidate, "Q01", expected_documents=["B", "A"])

    with pytest.raises(ComparisonMismatchError) as error:
        check_comparable(reference, candidate, questions, DATASET)

    message = str(error.value)
    _assert_issue(message, "candidate", "Q01", "expected_documents")
    assert "['A', 'B']" in message
    assert "['B', 'A']" in message


def _metric_question(
    qid: str, *, answerable: bool = True, expected_documents: list[str] | None = None
) -> Question:
    expected = (
        expected_documents
        if expected_documents is not None
        else ([f"DOC_{qid}"] if answerable else ["NONE"])
    )
    return Question.model_validate(
        {
            "id": qid,
            "question": f"What is {qid}?",
            "reference_answer": f"Answer for {qid}",
            "type": "simple" if answerable else "unanswerable",
            "answerable": answerable,
            "expected_documents": expected,
            "review_status": "draft_not_page_verified",
        }
    )


def _metric_chunk_id(label: str) -> str:
    """Return a chunk ID taken from a minimally valid Chunk model."""
    return Chunk.model_validate(
        {
            "chunk_id": f"test_{label}_p001_c001",
            "document_id": "TEST_DOCUMENT",
            "title": "Test document",
            "collection": "test",
            "source_path": "test.pdf",
            "source_url": "https://example.test/document",
            "page": 1,
            "page_end": 1,
            "text": "Test chunk text",
            "token_count": 3,
        }
    ).chunk_id


def _metric_record(question: Question, **updates: object) -> AnswerEvaluationRecord:
    record: dict[str, object] = {
        **question.model_dump(exclude={"answerable", "review_status"}),
        "answer": "An answer" if question.answerable else None,
        "citations": None,
        "insufficient_evidence": not question.answerable,
        "retrieved_chunk_ids": None,
        "cites_expected_document": None,
        "latency_s": 1.0,
        "error": None,
    }
    record.update(updates)
    return AnswerEvaluationRecord.model_validate(record)


def _metric_run(
    tmp_path: Path,
    role: str,
    questions: list[Question],
    record_updates: Mapping[str, Mapping[str, object]],
) -> EvaluationRun:
    """Make an in-memory run with summary counts consistent with its records."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    run = _run(tmp_path / role, " ".join(question.id for question in questions))
    records = [
        _metric_record(question, **record_updates.get(question.id, {})) for question in questions
    ]
    counts = run.summary.counts.model_copy(
        update={
            "records": len(records),
            "errors": sum(record.error is not None for record in records),
            "refusals": sum(record.insufficient_evidence is True for record in records),
            "invalid_citation": sum(record.error == "invalid_citation" for record in records),
            "answerable": sum(question.answerable for question in questions),
            "answerable_citation_hits": sum(
                record.cites_expected_document is True for record in records
            ),
        }
    )
    latencies = [record.latency_s for record in records]
    latency_summary = run.summary.latency_s.model_copy(
        update={
            "mean": sum(latencies) / len(latencies) if latencies else 0.0,
            "max": max(latencies, default=0.0),
        }
    )
    summary = run.summary.model_copy(update={"counts": counts, "latency_s": latency_summary})
    return run.model_copy(update={"records": records, "summary": summary})


def _metric_pair(
    tmp_path: Path,
    questions: list[Question],
    reference_updates: Mapping[str, Mapping[str, object]],
    candidate_updates: Mapping[str, Mapping[str, object]] | None = None,
) -> tuple[EvaluationRun, EvaluationRun]:
    return (
        _metric_run(tmp_path, "reference", questions, reference_updates),
        _metric_run(
            tmp_path,
            "candidate",
            questions,
            candidate_updates if candidate_updates is not None else reference_updates,
        ),
    )


def test_validate_retrieved_chunk_ids_accepts_known_empty_and_missing_ids(
    tmp_path: Path,
) -> None:
    questions = [_metric_question(qid) for qid in ("Q01", "Q02", "Q03")]
    updates = {
        "Q01": {"retrieved_chunk_ids": None},
        "Q02": {"retrieved_chunk_ids": []},
        "Q03": {"retrieved_chunk_ids": [_metric_chunk_id("known")]},
    }
    reference, candidate = _metric_pair(tmp_path, questions, updates)

    assert (
        validate_retrieved_chunk_ids(reference, candidate, {_metric_chunk_id("known"): "DOC_Q03"})
        is None
    )


@pytest.mark.parametrize("role", ["reference", "candidate"])
@pytest.mark.parametrize(
    ("qid", "answerable", "retrieved", "error", "insufficient_evidence"),
    [
        (
            "Q01",
            True,
            [
                _metric_chunk_id("known_1"),
                _metric_chunk_id("known_2"),
                _metric_chunk_id("known_3"),
                _metric_chunk_id("known_4"),
                _metric_chunk_id("known_5"),
                _metric_chunk_id("unknown_rank_six"),
            ],
            "TimeoutError",
            True,
        ),
        ("Q06", False, [_metric_chunk_id("unknown_unanswerable")], None, True),
    ],
)
def test_validate_retrieved_chunk_ids_rejects_unknown_ids_with_context(
    tmp_path: Path,
    role: str,
    qid: str,
    answerable: bool,
    retrieved: list[str],
    error: str | None,
    insufficient_evidence: bool,
) -> None:
    question = _metric_question(qid, answerable=answerable)
    updates = {
        qid: {
            "retrieved_chunk_ids": retrieved,
            "error": error,
            "insufficient_evidence": insufficient_evidence,
        }
    }
    reference_updates = updates if role == "reference" else {}
    candidate_updates = updates if role == "candidate" else {}
    reference, candidate = _metric_pair(tmp_path, [question], reference_updates, candidate_updates)
    known_chunks = {chunk_id: "DOC_KNOWN" for chunk_id in retrieved[:-1]}
    unknown_chunk = retrieved[-1]

    with pytest.raises(ValueError) as error_info:
        validate_retrieved_chunk_ids(reference, candidate, known_chunks)

    message = str(error_info.value)
    assert f"[{role}]" in message
    assert qid in message
    assert unknown_chunk in message


def test_compute_metrics_matches_six_attempt_contract_example(tmp_path: Path) -> None:
    questions = [
        _metric_question("Q01", expected_documents=["OTHER_DOC", "DOC_A_01"]),
        _metric_question("Q02"),
        _metric_question("Q03"),
        _metric_question("Q04"),
        _metric_question("Q05", answerable=False),
        _metric_question("Q06", answerable=False),
    ]
    updates = {
        "Q01": {
            "retrieved_chunk_ids": [
                _metric_chunk_id("noise_1"),
                _metric_chunk_id("noise_2"),
                _metric_chunk_id("noise_3"),
                _metric_chunk_id("expected_1"),
            ],
            "cites_expected_document": True,
            "insufficient_evidence": False,
            "latency_s": 1.0,
        },
        "Q02": {
            "retrieved_chunk_ids": [],
            "insufficient_evidence": True,
            "latency_s": 2.0,
        },
        "Q03": {
            "error": "TimeoutError",
            "insufficient_evidence": True,
            "latency_s": 30.0,
        },
        "Q04": {
            "retrieved_chunk_ids": [_metric_chunk_id("expected_4")],
            "error": "invalid_citation",
            "latency_s": 6.0,
        },
        "Q05": {"insufficient_evidence": True, "latency_s": 3.0},
        "Q06": {
            "retrieved_chunk_ids": [_metric_chunk_id("unrelated_6")],
            "answer": "An unsupported answer",
            "insufficient_evidence": False,
            "latency_s": 5.0,
        },
    }
    reference, candidate = _metric_pair(tmp_path, questions, updates)
    document_by_chunk = {
        _metric_chunk_id("noise_1"): "NOISE",
        _metric_chunk_id("noise_2"): "NOISE",
        _metric_chunk_id("noise_3"): "NOISE",
        _metric_chunk_id("expected_1"): "DOC_A_01",
        _metric_chunk_id("expected_4"): "DOC_Q04",
        _metric_chunk_id("unrelated_6"): "UNRELATED",
    }

    result = compute_metrics(reference, candidate, questions, document_by_chunk)

    assert isinstance(result, ComparisonData)
    assert [metric.name for metric in result.metrics] == [
        "retrieval_coverage",
        "expected_document_hit_at_5",
        "citation_hit",
        "execution_error",
        "invalid_citation",
        "false_refusal",
        "unanswerable_refusal",
        "latency_p50_s",
        "latency_p95_s",
    ]
    expected_rates = [
        ("answerable", 3, 4, 0.75),
        ("observed_retrieval", 2, 3, 2 / 3),
        ("answerable", 1, 4, 0.25),
        ("all", 2, 6, 1 / 3),
        ("all", 1, 6, 1 / 6),
        ("answerable", 1, 4, 0.25),
        ("unanswerable", 1, 2, 0.5),
    ]
    for metric, (population, numerator, denominator, value) in zip(
        result.metrics[:7], expected_rates
    ):
        for side in (metric.reference, metric.candidate):
            assert isinstance(side, RateMetricResult)
            assert (side.population, side.numerator, side.denominator) == (
                population,
                numerator,
                denominator,
            )
            assert side.value == pytest.approx(value)
    expected_percentiles = [(50, 4, 2.5), (95, 4, 4.7)]
    for metric, (percentile, sample_size, value) in zip(result.metrics[7:], expected_percentiles):
        for side in (metric.reference, metric.candidate):
            assert isinstance(side, PercentileMetricResult)
            assert (side.population, side.sample_size, side.percentile) == (
                "successful",
                sample_size,
                percentile,
            )
            assert side.value == pytest.approx(value)
    assert all(metric.absolute_difference == 0.0 for metric in result.metrics)
    assert all(not metric.question_ids_with_different_outcomes for metric in result.metrics)
    assert result.percentile_method == "linear"
    assert result.reference_error_latencies == {"Q03": 30.0, "Q04": 6.0}
    assert result.candidate_error_latencies == {"Q03": 30.0, "Q04": 6.0}


def test_compute_metrics_uses_rank_five_cutoff_and_multiple_expected_documents(
    tmp_path: Path,
) -> None:
    questions = [
        _metric_question("Q01", expected_documents=["DOC_ONE", "DOC_TWO"]),
        _metric_question("Q02"),
        _metric_question("Q03"),
    ]
    updates = {
        "Q01": {
            "retrieved_chunk_ids": [
                _metric_chunk_id("x1"),
                _metric_chunk_id("x2"),
                _metric_chunk_id("x3"),
                _metric_chunk_id("hit_rank_four"),
            ]
        },
        "Q02": {
            "retrieved_chunk_ids": [
                _metric_chunk_id("y1"),
                _metric_chunk_id("y2"),
                _metric_chunk_id("y3"),
                _metric_chunk_id("y4"),
                _metric_chunk_id("hit_rank_five"),
            ]
        },
        "Q03": {
            "retrieved_chunk_ids": [
                _metric_chunk_id("z1"),
                _metric_chunk_id("z2"),
                _metric_chunk_id("z3"),
                _metric_chunk_id("z4"),
                _metric_chunk_id("z5"),
                _metric_chunk_id("hit_rank_six"),
            ]
        },
    }
    reference, candidate = _metric_pair(tmp_path, questions, updates)
    document_by_chunk = {
        **{_metric_chunk_id(f"x{i}"): "NOISE" for i in range(1, 4)},
        _metric_chunk_id("hit_rank_four"): "DOC_TWO",
        **{_metric_chunk_id(f"y{i}"): "NOISE" for i in range(1, 5)},
        _metric_chunk_id("hit_rank_five"): "DOC_Q02",
        **{_metric_chunk_id(f"z{i}"): "NOISE" for i in range(1, 6)},
        _metric_chunk_id("hit_rank_six"): "DOC_Q03",
    }

    result = compute_metrics(reference, candidate, questions, document_by_chunk)

    hit_at_five = result.metrics[1].reference
    assert isinstance(hit_at_five, RateMetricResult)
    assert (hit_at_five.numerator, hit_at_five.denominator, hit_at_five.value) == (
        2,
        3,
        2 / 3,
    )


def test_compute_metrics_tracks_equal_rates_with_different_question_outcomes(
    tmp_path: Path,
) -> None:
    questions = [_metric_question(qid) for qid in ("Q01", "Q02", "Q03")]
    reference_updates = {
        "Q01": {"retrieved_chunk_ids": []},
        "Q02": {"retrieved_chunk_ids": None},
        "Q03": {"retrieved_chunk_ids": [_metric_chunk_id("chunk_3")]},
    }
    candidate_updates = {
        "Q01": {"retrieved_chunk_ids": None},
        "Q02": {"retrieved_chunk_ids": [_metric_chunk_id("chunk_2")]},
        "Q03": {"retrieved_chunk_ids": [_metric_chunk_id("chunk_3")]},
    }
    reference, candidate = _metric_pair(tmp_path, questions, reference_updates, candidate_updates)

    result = compute_metrics(
        reference,
        candidate,
        questions,
        {
            _metric_chunk_id("chunk_2"): "DOC_Q02",
            _metric_chunk_id("chunk_3"): "DOC_Q03",
        },
    )

    coverage = result.metrics[0]
    assert isinstance(coverage.reference, RateMetricResult)
    assert isinstance(coverage.candidate, RateMetricResult)
    assert coverage.reference.value == coverage.candidate.value == 2 / 3
    assert coverage.absolute_difference == 0.0
    assert coverage.question_ids_with_different_outcomes == ["Q01", "Q02"]


def test_compute_metrics_hit_rate_includes_new_observation_in_denominator(
    tmp_path: Path,
) -> None:
    questions = [_metric_question("Q01"), _metric_question("Q02")]
    reference_updates = {
        "Q01": {"retrieved_chunk_ids": [_metric_chunk_id("hit_1")]},
        "Q02": {"retrieved_chunk_ids": None},
    }
    candidate_updates = {
        "Q01": {"retrieved_chunk_ids": [_metric_chunk_id("hit_1")]},
        "Q02": {"retrieved_chunk_ids": []},
    }
    reference, candidate = _metric_pair(tmp_path, questions, reference_updates, candidate_updates)

    result = compute_metrics(
        reference, candidate, questions, {_metric_chunk_id("hit_1"): "DOC_Q01"}
    )

    hit_at_five = result.metrics[1]
    assert isinstance(hit_at_five.reference, RateMetricResult)
    assert isinstance(hit_at_five.candidate, RateMetricResult)
    assert (hit_at_five.reference.numerator, hit_at_five.reference.denominator) == (1, 1)
    assert (hit_at_five.candidate.numerator, hit_at_five.candidate.denominator) == (1, 2)
    assert hit_at_five.absolute_difference == 0.5
    assert hit_at_five.question_ids_with_different_outcomes == ["Q02"]


def test_compute_metrics_handles_empty_single_and_empty_string_error_populations(
    tmp_path: Path,
) -> None:
    empty_reference, empty_candidate = _metric_pair(tmp_path / "empty", [], {})
    empty_result = compute_metrics(empty_reference, empty_candidate, [], {})
    assert all(
        isinstance(metric.reference, RateMetricResult)
        and metric.reference.denominator == 0
        and metric.reference.value is None
        for metric in empty_result.metrics[:7]
    )
    assert all(
        isinstance(metric.reference, PercentileMetricResult)
        and metric.reference.sample_size == 0
        and metric.reference.value is None
        for metric in empty_result.metrics[7:]
    )
    assert all(metric.absolute_difference is None for metric in empty_result.metrics)

    question = _metric_question("Q01")
    reference, candidate = _metric_pair(
        tmp_path,
        [question],
        {"Q01": {"latency_s": 3.0, "retrieved_chunk_ids": []}},
        {
            "Q01": {
                "latency_s": 7.0,
                "error": "",
                "insufficient_evidence": True,
                "retrieved_chunk_ids": None,
            }
        },
    )
    result = compute_metrics(reference, candidate, [question], {})

    for metric in result.metrics[7:]:
        assert isinstance(metric.reference, PercentileMetricResult)
        assert isinstance(metric.candidate, PercentileMetricResult)
        assert metric.reference.sample_size == 1
        assert metric.reference.value == 3.0
        assert metric.candidate.sample_size == 0
        assert metric.candidate.value is None
        assert metric.absolute_difference is None
    execution_error = result.metrics[3]
    assert isinstance(execution_error.candidate, RateMetricResult)
    assert (execution_error.candidate.numerator, execution_error.candidate.denominator) == (1, 1)
    false_refusal = result.metrics[5]
    assert isinstance(false_refusal.candidate, RateMetricResult)
    assert false_refusal.candidate.numerator == 0
    assert result.candidate_error_latencies == {"Q01": 7.0}


def test_compute_metrics_uses_linear_percentile_interpolation(tmp_path: Path) -> None:
    questions = [_metric_question("Q01"), _metric_question("Q02")]
    updates = {
        "Q01": {"latency_s": 1.0, "retrieved_chunk_ids": []},
        "Q02": {"latency_s": 3.0, "retrieved_chunk_ids": []},
    }
    reference, candidate = _metric_pair(tmp_path, questions, updates)

    result = compute_metrics(reference, candidate, questions, {})

    assert result.metrics[7].reference.value == 2.0
    assert result.metrics[8].reference.value == pytest.approx(2.9)
    assert result.metrics[7].candidate.value == 2.0
    assert result.metrics[8].candidate.value == pytest.approx(2.9)


def test_compute_metrics_does_not_repeat_chunk_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    question = _metric_question("Q01")
    updates = {"Q01": {"retrieved_chunk_ids": [_metric_chunk_id("known_chunk")]}}
    reference, candidate = _metric_pair(tmp_path, [question], updates)

    def reject_revalidation(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("compute_metrics must assume validated chunk IDs")

    monkeypatch.setattr("mini_rag.comparison.validate_retrieved_chunk_ids", reject_revalidation)

    compute_metrics(
        reference,
        candidate,
        [question],
        {_metric_chunk_id("known_chunk"): "DOC_Q01"},
    )


def _comparison_report(tmp_path: Path) -> str:
    questions = [_metric_question(qid) for qid in ("Q03", "Q01")]
    chunk_id = _metric_chunk_id("report")
    reference, candidate = _metric_pair(
        tmp_path,
        questions,
        {"Q03": {"retrieved_chunk_ids": []}},
        {
            "Q01": {
                "retrieved_chunk_ids": [chunk_id, _metric_chunk_id("second")],
                "citations": [
                    {
                        "ref": 1,
                        "chunk_id": chunk_id,
                        "document_id": "DOC_Q01",
                        "page": 2,
                        "page_end": 3,
                    }
                ],
                "cites_expected_document": True,
            }
        },
    )
    metrics = compute_metrics(
        reference,
        candidate,
        questions,
        {
            chunk_id: "DOC_Q01",
            _metric_chunk_id("second"): "OTHER",
        },
    )
    return render_comparison_report(
        reference,
        candidate,
        [],
        metrics,
        "python eval/compare_week02.py",
        {"plain-python": 10, "haystack": 20, "shared": 30},
        ("Q01", "../traces/one trace.json"),
    )


def test_report_formats_rates_latency_differences_and_missing_values(tmp_path: Path) -> None:
    report = _comparison_report(tmp_path)
    assert (
        "| citation_hit | 0.00% (answerable; 0/2) | 50.00% (answerable; 1/2) | 50.00 percentage points |"
        in report
    )
    assert (
        "| latency_p95_s | 1.00 s (successful; n=2) | 1.00 s (successful; n=2) | 0.00 s |" in report
    )
    assert "unavailable (unanswerable; 0/0)" in report
    assert "Percentile method: linear." in report


def test_report_keeps_tied_rate_evidence_in_question_order(tmp_path: Path) -> None:
    report = _comparison_report(tmp_path)
    assert (
        "| retrieval_coverage | 50.00% (answerable; 1/2) | 50.00% (answerable; 1/2) | 0.00 percentage points |"
        in report
    )
    section = report.split("### retrieval_coverage\n", 1)[1].split("\n### ", 1)[0]
    assert section.index("| Q03 |") < section.index("| Q01 |")
    assert "| Q03 | Retrieved chunks | [] | not recorded |" in unescape(section)
    assert (
        "| Q01 | Retrieved chunks | not recorded | 1: test_report_p001_c001, 2: test_second_p001_c001 |"
        in section
    )
    assert "DOC_Q01 (pp. 2–3)" in section
    assert (
        "| Q01 | Supporting evidence | — | [Candidate trace](../traces/one%20trace.json) |"
        in section
    )
    assert "| Q03 | Supporting evidence" not in section


@pytest.fixture
def comparison_cli(tmp_path: Path) -> tuple[Path, list[str]]:
    repo = tmp_path / "repo"
    source_repo = Path(__file__).resolve().parents[1]
    (repo / "eval").mkdir(parents=True)
    shutil.copyfile(source_repo / "eval/compare_week02.py", repo / "eval/compare_week02.py")
    for relative in (
        "src/mini_rag/ask.py",
        "src/mini_rag/evaluation.py",
        "src/mini_rag/retrieve.py",
        "eval/run_baseline.py",
        "src/mini_rag/haystack_pipeline/nested/component.py",
        "eval/run_haystack.py",
        "src/mini_rag/evaluation_artifacts.py",
        "src/mini_rag/models.py",
        "src/mini_rag/comparison.py",
    ):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# counted\n\npass\n", encoding="utf-8")

    question = _metric_question("Q01")
    (repo / "questions.jsonl").write_text(question.model_dump_json() + "\n", encoding="utf-8")
    chunk = Chunk.model_validate(
        {
            "chunk_id": _metric_chunk_id("report"),
            "document_id": "DOC_Q01",
            "title": "Document",
            "collection": "test",
            "source_path": "test.pdf",
            "source_url": "https://example.test/document",
            "page": 1,
            "page_end": 1,
            "text": "Example",
            "token_count": 1,
        }
    )
    (repo / "chunks.jsonl").write_text(chunk.model_dump_json() + "\n", encoding="utf-8")
    runs = _metric_pair(repo, [question], {"Q01": {"retrieved_chunk_ids": [chunk.chunk_id]}})
    for run in runs:
        run = _with_configuration(
            run,
            dataset_sha256=calculate_file_sha(repo / "questions.jsonl"),
            chunks_sha256=calculate_file_sha(repo / "chunks.jsonl"),
        )
        (run.output_dir / "baseline.jsonl").write_text(
            "".join(record.model_dump_json() + "\n" for record in run.records),
            encoding="utf-8",
        )
        (run.output_dir / "baseline_summary.json").write_text(
            run.summary.model_dump_json(),
            encoding="utf-8",
        )
    args = [
        "--baseline",
        "reference",
        "--candidate",
        "candidate",
        "--questions",
        "questions.jsonl",
        "--chunks",
        "chunks.jsonl",
        "--output",
        "reports/report with space.md",
    ]
    return repo, args


def _compare_cli(repo: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    source = Path(__file__).resolve().parents[1] / "src"
    return subprocess.run(
        [sys.executable, "eval/compare_week02.py", *args],
        cwd=repo,
        check=False,
        env={**os.environ, "PYTHONPATH": str(source), "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )


@pytest.mark.parametrize(
    "option", ["--baseline", "--candidate", "--questions", "--chunks", "--output"]
)
def test_compare_cli_requires_each_path(
    comparison_cli: tuple[Path, list[str]], option: str
) -> None:
    repo, args = comparison_cli
    index = args.index(option)
    result = _compare_cli(repo, args[:index] + args[index + 2 :])
    assert result.returncode == 2
    assert option in result.stderr
    assert not (repo / "reports").exists()


def test_compare_cli_regenerates_identical_bytes(comparison_cli: tuple[Path, list[str]]) -> None:
    repo, args = comparison_cli
    result = _compare_cli(repo, args)
    assert result.returncode == 0, result.stderr
    output = repo / args[-1]
    content = output.read_bytes()
    assert (
        b"\r" not in content and not content.startswith(b"\xef\xbb\xbf") and content.endswith(b"\n")
    )
    report = content.decode("utf-8")
    assert "| plain-python | 8 |\n| haystack | 4 |\n| shared | 6 |" in report

    command = shlex.split(next(line for line in report.splitlines() if line.startswith("python ")))
    assert command[:2] == ["python", "eval/compare_week02.py"]
    assert "--force-overwrite" in command and repo.as_posix() not in report
    result = _compare_cli(repo, command[2:])
    assert result.returncode == 0, result.stderr
    assert output.read_bytes() == content


def test_compare_cli_refuses_existing_report_without_force(
    comparison_cli: tuple[Path, list[str]],
) -> None:
    repo, args = comparison_cli
    output = repo / args[-1]
    output.parent.mkdir()
    output.write_bytes(b"keep me")
    result = _compare_cli(repo, args)
    assert result.returncode != 0 and "already exists" in result.stderr
    assert output.read_bytes() == b"keep me"


@pytest.mark.parametrize(
    ("fault", "diagnostic"),
    [
        ("chunks hash", "Chunks SHA-256 mismatch"),
        ("questions hash", "dataset SHA256 in the summary differs"),
        ("unknown chunk", "Unknown chunk ID"),
        ("duplicate chunk", "duplicate chunk ID"),
    ],
)
def test_compare_cli_preserves_report_on_invalid_inputs_with_force(
    comparison_cli: tuple[Path, list[str]],
    fault: str,
    diagnostic: str,
) -> None:
    repo, args = comparison_cli
    output = repo / args[-1]
    output.parent.mkdir()
    output.write_bytes(b"keep me")
    chunks = repo / "chunks.jsonl"
    original = chunks.read_text(encoding="utf-8")
    if fault == "questions hash":
        (repo / "questions.jsonl").write_bytes((repo / "questions.jsonl").read_bytes().rstrip())
    else:
        content = (
            original + original
            if fault == "duplicate chunk"
            else original.replace("test_report_p001_c001", "different_p001_c001")
        )
        chunks.write_text(content, encoding="utf-8")
        if fault != "chunks hash":
            for role in ("reference", "candidate"):
                summary_path = repo / role / "baseline_summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                summary["configuration"]["chunks_sha256"] = calculate_file_sha(chunks)
                summary_path.write_text(json.dumps(summary), encoding="utf-8")
    result = _compare_cli(repo, [*args, "--force-overwrite"])
    assert result.returncode != 0 and diagnostic in result.stderr
    assert output.read_bytes() == b"keep me"


def test_compare_cli_rejects_path_outside_repository(
    comparison_cli: tuple[Path, list[str]],
) -> None:
    repo, args = comparison_cli
    result = _compare_cli(repo, [*args[:-1], "../outside.md", "--force-overwrite"])
    assert result.returncode != 0 and "inside the repository" in result.stderr
    assert not (repo.parent / "outside.md").exists()
