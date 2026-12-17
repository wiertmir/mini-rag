from collections import Counter
from pathlib import Path

import pytest

from mini_rag.comparison import check_comparable
from mini_rag.errors import ComparisonMismatchError, MismatchDetail
from mini_rag.evaluation_artifacts import EvaluationRun
from mini_rag.models import AnswerEvaluationRecord, AnswerEvaluationSummary, Question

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


def _mismatches(
    tmp_path: Path, *, source: str = SOURCE, reference: str = SOURCE, candidate: str = SOURCE
) -> Counter[MismatchDetail]:
    reference_run = _run(tmp_path / "reference", reference)
    candidate_run = _run(tmp_path / "candidate", candidate)
    questions = [_question(i) for i in source.split()]

    with pytest.raises(ComparisonMismatchError) as exc:
        check_comparable(reference_run, candidate_run, questions, DATASET)

    # The exception currently has no public details accessor.
    return Counter(exc.value._details)


def test_5b_reference_gap_without_order_error(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q04")
    assert errors == Counter([MismatchDetail("reference.missing", "Q02", None)])


def test_5b_reference_equal_length_replacement(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q09 Q03 Q04")
    assert errors == Counter(
        [
            MismatchDetail("reference.extra", None, "Q09"),
            MismatchDetail("reference.missing", "Q02", None),
        ]
    )


def test_5b_reference_first_order_difference(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q02 Q04")
    assert errors == Counter([MismatchDetail("reference.order", "Q02", "Q03")])


def test_5b_reference_missing_extra_and_reordered_common_ids(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q04 Q03 Q09")
    assert errors == Counter(
        [
            MismatchDetail("reference.extra", None, "Q09"),
            MismatchDetail("reference.missing", "Q02", None),
            MismatchDetail("reference.order", "Q03", "Q04"),
        ]
    )


def test_5b_candidate_gap_without_order_error(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q01 Q03 Q04")
    assert errors == Counter([MismatchDetail("candidate.missing", "Q02", None)])


def test_5b_candidate_equal_length_replacement(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q01 Q09 Q03 Q04")
    assert errors == Counter(
        [
            MismatchDetail("candidate.extra", None, "Q09"),
            MismatchDetail("candidate.missing", "Q02", None),
        ]
    )


def test_5b_candidate_first_order_difference(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q01 Q03 Q02 Q04")
    assert errors == Counter([MismatchDetail("candidate.order", "Q02", "Q03")])


def test_5b_candidate_missing_extra_and_reordered_common_ids(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q01 Q04 Q03 Q09")
    assert errors == Counter(
        [
            MismatchDetail("candidate.extra", None, "Q09"),
            MismatchDetail("candidate.missing", "Q02", None),
            MismatchDetail("candidate.order", "Q03", "Q04"),
        ]
    )


def test_5b_both_runs_gap_without_order_error(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q04", candidate="Q01 Q03 Q04")
    assert errors == Counter(
        [
            MismatchDetail("candidate.missing", "Q02", None),
            MismatchDetail("reference.missing", "Q02", None),
        ]
    )


def test_5b_both_runs_equal_length_replacement(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q09 Q03 Q04", candidate="Q01 Q09 Q03 Q04")
    assert errors == Counter(
        [
            MismatchDetail("candidate.extra", None, "Q09"),
            MismatchDetail("candidate.missing", "Q02", None),
            MismatchDetail("reference.extra", None, "Q09"),
            MismatchDetail("reference.missing", "Q02", None),
        ]
    )


def test_5b_both_runs_first_order_difference(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q02 Q04", candidate="Q01 Q03 Q02 Q04")
    assert errors == Counter(
        [
            MismatchDetail("candidate.order", "Q02", "Q03"),
            MismatchDetail("reference.order", "Q02", "Q03"),
        ]
    )


def test_5b_both_runs_missing_extra_and_reordered_common_ids(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q04 Q03 Q09", candidate="Q01 Q04 Q03 Q09")
    assert errors == Counter(
        [
            MismatchDetail("candidate.extra", None, "Q09"),
            MismatchDetail("candidate.missing", "Q02", None),
            MismatchDetail("candidate.order", "Q03", "Q04"),
            MismatchDetail("reference.extra", None, "Q09"),
            MismatchDetail("reference.missing", "Q02", None),
            MismatchDetail("reference.order", "Q03", "Q04"),
        ]
    )


def test_5b_reports_each_missing_id_once(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03")
    assert errors == Counter(
        [
            MismatchDetail("reference.missing", "Q02", None),
            MismatchDetail("reference.missing", "Q04", None),
        ]
    )


def test_5b_reports_each_extra_id_once(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, candidate="Q08 Q01 Q02 Q09 Q03 Q04")
    assert errors == Counter(
        [
            MismatchDetail("candidate.extra", None, "Q08"),
            MismatchDetail("candidate.extra", None, "Q09"),
        ]
    )


def test_5b_runs_have_different_errors(tmp_path: Path) -> None:
    errors = _mismatches(tmp_path, reference="Q01 Q03 Q04", candidate="Q01 Q03 Q02 Q04")
    assert errors == Counter(
        [
            MismatchDetail("candidate.order", "Q02", "Q03"),
            MismatchDetail("reference.missing", "Q02", None),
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
    assert errors == Counter([MismatchDetail("candidate.order", "Q03", "Q01")])
