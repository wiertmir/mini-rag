"""Build the week 02 comparison report from saved evaluation artifacts."""

import argparse
import asyncio
import json
import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from mini_rag.comparison import (
    check_comparable,
    compute_metrics,
    render_comparison_report,
    validate_retrieved_chunk_ids,
)
from mini_rag.evaluation import load_questions_async
from mini_rag.evaluation_artifacts import load_evaluation_run_async
from mini_rag.hashing import calculate_file_sha
from mini_rag.models import Chunk

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PATHS = ("baseline", "candidate", "questions", "chunks", "output")


def _inside_repository(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f"Path must resolve inside the repository: {path}")
    return resolved


def _reproduction_command(paths: dict[str, Path], trace: Path | None) -> str:
    command = ["python", "eval/compare_week02.py"]
    for name in REQUIRED_PATHS:
        command.extend((f"--{name}", "./" + paths[name].relative_to(ROOT).as_posix()))
    if trace is not None:
        command.extend(("--candidate-trace", "./" + trace.relative_to(ROOT).as_posix()))
    if any("\r" in arg or "\n" in arg for arg in command):
        raise ValueError("Paths must not contain line breaks")
    return shlex.join([*command, "--force-overwrite"])


def _load_document_by_chunk(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            try:
                chunk = Chunk.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if chunk.chunk_id in result:
                raise ValueError(f"{path}:{number}: duplicate chunk ID {chunk.chunk_id!r}")
            result[chunk.chunk_id] = chunk.document_id
    return result


def _source_line_counts() -> dict[str, int]:
    groups = {
        "plain-python": [
            ROOT / "src/mini_rag/ask.py",
            ROOT / "src/mini_rag/evaluation.py",
            ROOT / "src/mini_rag/retrieve.py",
            ROOT / "eval/run_baseline.py",
        ],
        "haystack": [
            *sorted((ROOT / "src/mini_rag/haystack_pipeline").rglob("*.py")),
            ROOT / "eval/run_haystack.py",
        ],
        "shared": [
            ROOT / "src/mini_rag/evaluation_artifacts.py",
            ROOT / "src/mini_rag/models.py",
            ROOT / "src/mini_rag/comparison.py",
        ],
    }
    counts: dict[str, int] = {}
    for name, paths in groups.items():
        count = 0
        for path in paths:
            with _inside_repository(path).open(encoding="utf-8") as source:
                count += sum(bool(line.strip()) for line in source)
        counts[name] = count
    return counts


async def _build_report_async(paths: dict[str, Path], trace_path: Path | None, command: str) -> str:
    reference = await load_evaluation_run_async(paths["baseline"])
    candidate = await load_evaluation_run_async(paths["candidate"])
    questions = [question async for question in load_questions_async(paths["questions"])]
    notes = check_comparable(
        reference, candidate, questions, calculate_file_sha(paths["questions"])
    )

    chunks_sha = calculate_file_sha(paths["chunks"])
    for name, run in (("baseline", reference), ("candidate", candidate)):
        expected = run.summary.configuration.chunks_sha256
        if chunks_sha != expected:
            raise ValueError(
                f"Chunks SHA-256 mismatch for {name}: expected {expected}, got {chunks_sha}"
            )
    document_by_chunk = _load_document_by_chunk(paths["chunks"])
    validate_retrieved_chunk_ids(reference, candidate, document_by_chunk)

    trace = None
    if trace_path is not None:
        data = json.loads(trace_path.read_text(encoding="utf-8"))
        qid = data.get("question_id") if isinstance(data, dict) else None
        if not isinstance(qid, str) or not any(record.id == qid for record in candidate.records):
            raise ValueError(
                "Candidate trace must contain a string question_id from the candidate run"
            )
        trace = (qid, Path(os.path.relpath(trace_path, paths["output"].parent)).as_posix())

    comparison = compute_metrics(reference, candidate, questions, document_by_chunk)
    return render_comparison_report(
        reference, candidate, notes, comparison, command, _source_line_counts(), trace
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in REQUIRED_PATHS:
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--candidate-trace", type=Path)
    parser.add_argument("--force-overwrite", action="store_true")
    args = parser.parse_args(argv)

    try:
        paths = {name: _inside_repository(getattr(args, name)) for name in REQUIRED_PATHS}
        trace = (
            _inside_repository(args.candidate_trace) if args.candidate_trace is not None else None
        )
        output = paths["output"]
        if output.exists() and not args.force_overwrite:
            raise FileExistsError(f"Output already exists: {output}; use --force-overwrite")
        command = _reproduction_command(paths, trace)
        report = asyncio.run(_build_report_async(paths, trace, command))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open(
            "w" if args.force_overwrite else "x", encoding="utf-8", newline="\n"
        ) as target:
            target.write(report)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
