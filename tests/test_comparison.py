from collections import Counter
from pathlib import Path

import pytest

from mini_rag.comparison import check_comparable
from mini_rag.errors import ComparisonMismatchError
from mini_rag.evaluation_artifacts import EvaluationRun
from mini_rag.hashing import calculate_file_sha
from mini_rag.models import (
    AnswerEvaluationRecord,
    AnswerEvaluationSummary,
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
