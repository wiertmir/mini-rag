from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mini_rag.errors import InputContentError
from mini_rag.evaluation_artifacts import load_evaluation_run_async
from mini_rag.models import AnswerEvaluationRecord, AnswerEvaluationSummary


def _record(record_id: str = "Q01", **updates: Any) -> AnswerEvaluationRecord:
    record: dict[str, Any] = {
        "id": record_id,
        "type": "simple",
        "question": f"Question {record_id}",
        "reference_answer": f"Answer {record_id}",
        "expected_documents": ["A"],
        "answer": "Answer [1]",
        "citations": [],
        "insufficient_evidence": False,
        "retrieved_chunk_ids": [],
        "cites_expected_document": True,
        "latency_s": 0.1,
        "error": None,
    }
    record.update(updates)
    return AnswerEvaluationRecord.model_validate(record)


def _summary(records: list[AnswerEvaluationRecord]) -> AnswerEvaluationSummary:
    return AnswerEvaluationSummary.model_validate(
        {
            "configuration": {
                "answer_model": "answer-model",
                "embedding_model": "embedding-model",
                "top_k": 3,
                "chunks_sha256": "b" * 64,
                "dataset_sha256": "a" * 64,
                "prompt_sha256": "c" * 64,
                "ingest_parameters": {
                    "tokenizer": "test",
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
                "errors": sum(record.error is not None for record in records),
                "refusals": sum(record.insufficient_evidence is True for record in records),
                "invalid_citation": sum(record.error == "invalid_citation" for record in records),
                "answerable": 1,
                "answerable_citation_hits": sum(
                    record.cites_expected_document is True for record in records
                ),
            },
            "latency_s": {"mean": 0.1, "max": 0.2},
        }
    )


def _write_run(
    directory: Path,
    records: list[AnswerEvaluationRecord] | None = None,
    summary: AnswerEvaluationSummary | None = None,
    *,
    records_text: str | None = None,
    summary_text: str | None = None,
) -> None:
    directory.mkdir()
    valid_records = records or [_record()]
    (directory / "baseline.jsonl").write_text(
        records_text
        if records_text is not None
        else "".join(record.model_dump_json() + "\n" for record in valid_records),
        encoding="utf-8",
        newline="",
    )
    (directory / "baseline_summary.json").write_text(
        summary_text
        if summary_text is not None
        else (summary or _summary(valid_records)).model_dump_json(),
        encoding="utf-8",
        newline="",
    )


async def test_loader_accepts_valid_records_and_crlf(tmp_path: Path) -> None:
    records = [_record("Q01"), _record("Q02")]
    directory = tmp_path / "run"
    _write_run(
        directory,
        records,
        _summary(records),
        records_text="".join(record.model_dump_json() + "\r\n" for record in records),
    )

    run = await load_evaluation_run_async(directory)

    assert run.output_dir == directory
    assert [record.id for record in run.records] == ["Q01", "Q02"]
    assert run.summary.counts.records == 2


@pytest.mark.parametrize("missing", ["baseline.jsonl", "baseline_summary.json"])
async def test_loader_propagates_missing_file(tmp_path: Path, missing: str) -> None:
    directory = tmp_path / "run"
    _write_run(directory)
    (directory / missing).unlink()

    with pytest.raises(FileNotFoundError):
        await load_evaluation_run_async(directory)


@pytest.mark.parametrize(
    ("records_text", "summary_text"),
    [
        ("not json\n", None),
        ('{"id":"Q01"}\n', None),
        (None, ""),
        (None, "not json"),
        (None, "{}"),
    ],
    ids=[
        "invalid-json-record",
        "invalid-record",
        "empty-summary",
        "invalid-json-summary",
        "invalid-summary",
    ],
)
async def test_loader_rejects_malformed_files(
    tmp_path: Path, records_text: str, summary_text: str | None
) -> None:
    directory = tmp_path / "run"
    _write_run(directory, records_text=records_text, summary_text=summary_text)

    with pytest.raises(ValidationError):
        await load_evaluation_run_async(directory)


@pytest.mark.parametrize("blank_line", ["\n", "   \n"], ids=["blank", "whitespace-only"])
async def test_loader_rejects_blank_record_lines(tmp_path: Path, blank_line: str) -> None:
    record = _record()
    directory = tmp_path / "run"
    _write_run(
        directory,
        [record],
        _summary([record]),
        records_text=record.model_dump_json() + "\n" + blank_line,
    )

    with pytest.raises(ValidationError):
        await load_evaluation_run_async(directory)


async def test_loader_checks_counts_for_empty_records_file(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    _write_run(directory, records_text="")

    with pytest.raises(InputContentError, match="counts.records"):
        await load_evaluation_run_async(directory)


async def test_loader_rejects_duplicate_record_ids_with_path_and_id(tmp_path: Path) -> None:
    records = [_record("Q01"), _record("Q01")]
    directory = tmp_path / "duplicate-run"
    _write_run(directory, records, _summary(records))

    with pytest.raises(InputContentError) as error:
        await load_evaluation_run_async(directory)

    assert str(directory) in str(error.value)
    assert "Q01" in str(error.value)


@pytest.mark.parametrize(
    ("count_name", "wrong_value", "actual_value", "diagnostic"),
    [
        ("records", 1, 2, "counts.records"),
        ("errors", 0, 1, "counts.errors"),
        ("invalid_citation", 0, 1, "counts.invalid_citation"),
        ("refusals", 1, 0, "counts.refusals"),
        ("answerable_citation_hits", 0, 1, "counts.answerable_citation_hits"),
    ],
)
async def test_loader_rejects_each_inconsistent_count(
    tmp_path: Path, count_name: str, wrong_value: int, actual_value: int, diagnostic: str
) -> None:
    records = [
        _record("Q01"),
        _record(
            "Q02",
            error="invalid_citation",
            answer=None,
            citations=None,
            insufficient_evidence=None,
            retrieved_chunk_ids=None,
            cites_expected_document=None,
        ),
    ]
    summary = _summary(records)
    counts = summary.counts.model_copy(update={count_name: wrong_value})
    summary = summary.model_copy(update={"counts": counts})
    directory = tmp_path / f"bad-{count_name}"
    _write_run(directory, records, summary)

    with pytest.raises(ValueError) as error:
        await load_evaluation_run_async(directory)

    message = str(error.value)
    assert str(directory) in message
    assert diagnostic in message
    assert str(wrong_value) in message
    assert str(actual_value) in message
