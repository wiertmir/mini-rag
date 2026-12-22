import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import AsyncMock, Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_ARGUMENTS = (
    ("--pipeline", "graph.yaml"),
    ("--store", "store.json"),
    ("--manifest", "manifest.json"),
    ("--questions", "questions.jsonl"),
    ("--output-dir", "results"),
    ("--answer-model", "fixture-answer"),
)


def load_haystack_cli(monkeypatch: pytest.MonkeyPatch, evaluator: AsyncMock) -> ModuleType:
    evaluation_module = ModuleType("mini_rag.haystack_pipeline.evaluation")
    evaluation_module.evaluate_haystack_async = evaluator
    monkeypatch.setitem(sys.modules, "mini_rag.haystack_pipeline.evaluation", evaluation_module)
    spec = importlib.util.spec_from_file_location(
        "haystack_evaluation_cli", REPO_ROOT / "eval" / "run_haystack.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    (
        "optional_arguments",
        "expected_top_k",
        "expected_min_best_score",
        "expected_trace",
        "expected_force",
    ),
    [
        ([], 5, None, None, False),
        (
            [
                "--top-k",
                "7",
                "--min-best-score",
                "0.65",
                "--trace",
                "traces/q02.json",
                "--force-overwrite",
            ],
            7,
            0.65,
            Path("traces/q02.json"),
            True,
        ),
    ],
)
async def test_haystack_cli_forwards_arguments_and_defaults(
    monkeypatch: pytest.MonkeyPatch,
    optional_arguments: list[str],
    expected_top_k: int,
    expected_min_best_score: float | None,
    expected_trace: Path | None,
    expected_force: bool,
) -> None:
    evaluate = AsyncMock()
    module = load_haystack_cli(monkeypatch, evaluate)
    generator = object()
    make_generator = Mock(return_value=generator)
    monkeypatch.setattr(module, "OpenAIChatGenerator", make_generator)

    arguments = [value for pair in REQUIRED_ARGUMENTS for value in pair]
    await module._run_async([*arguments, *optional_arguments])

    make_generator.assert_called_once_with(model="fixture-answer")
    evaluate.assert_awaited_once_with(
        Path("questions.jsonl"),
        Path("results"),
        generator,
        "fixture-answer",
        document_path=Path("store.json"),
        manifest_path=Path("manifest.json"),
        pipeline_path=Path("graph.yaml"),
        top_k=expected_top_k,
        min_best_score=expected_min_best_score,
        force_overwrite=expected_force,
        trace_path=expected_trace,
    )


@pytest.mark.parametrize("missing_argument", [flag for flag, _ in REQUIRED_ARGUMENTS])
async def test_haystack_cli_rejects_each_missing_required_argument(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    missing_argument: str,
) -> None:
    evaluate = AsyncMock()
    module = load_haystack_cli(monkeypatch, evaluate)
    make_generator = Mock()
    monkeypatch.setattr(module, "OpenAIChatGenerator", make_generator)
    arguments = [
        value for pair in REQUIRED_ARGUMENTS if pair[0] != missing_argument for value in pair
    ]

    with pytest.raises(SystemExit) as caught:
        await module._run_async(arguments)

    assert caught.value.code == 2
    assert missing_argument in capsys.readouterr().err
    make_generator.assert_not_called()
    evaluate.assert_not_awaited()


def test_haystack_cli_handles_value_error_with_exit_code_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = load_haystack_cli(monkeypatch, AsyncMock())
    monkeypatch.setattr(module.rich_struct.log, "configure", Mock())

    async def fail_setup(_argv: list[str] | None = None) -> None:
        raise ValueError("invalid offline graph")

    monkeypatch.setattr(module, "_run_async", fail_setup)

    with pytest.raises(SystemExit) as caught:
        module.main([])

    assert caught.value.code == 1
    assert "invalid offline graph" in capsys.readouterr().err
