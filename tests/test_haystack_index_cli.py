"""Offline tests for the Haystack import command (#89)."""

import json
import os
import re
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from haystack.document_stores.types import DuplicatePolicy

import mini_rag
from mini_rag.config import CONFIG_FILE_ENV_VAR, load_config
from mini_rag.haystack_pipeline.index_cli import HaystackIndexConfig, main
from mini_rag.haystack_pipeline.indexing import (
    DEFAULT_HAYSTACK_MANIFEST_PATH,
    DEFAULT_HAYSTACK_STORE_PATH,
)
from mini_rag.models import Chunk
from mini_rag.storage import save_index

FLAGS = (
    "--index-dir",
    "--chunks",
    "--store-path",
    "--manifest-path",
    "--duplicate-policy",
    "--rebuild",
)


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # main() starts its own event loop with asyncio.run. On Windows that loop
    # connects a loopback socketpair, so loopback stays allowed; anything else fails.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv(CONFIG_FILE_ENV_VAR, raising=False)
    monkeypatch.setenv("COLUMNS", "200")
    # Keep logs and config.toml lookups inside the test folder.
    monkeypatch.chdir(tmp_path)

    def deny_network(*args: object, **kwargs: object) -> None:
        pytest.fail("Index import command attempted network access")

    def guard(real: Callable[[socket.socket, Any], Any]) -> Callable[[socket.socket, Any], Any]:
        def connect(sock: socket.socket, address: Any) -> Any:
            if isinstance(address, tuple) and address[0] in LOOPBACK:
                return real(sock, address)
            return deny_network()

        return connect

    monkeypatch.setattr(socket.socket, "connect", guard(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard(socket.socket.connect_ex))
    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)


def write_index(root: Path, matrix: np.ndarray, text: str = "Shared text") -> tuple[Path, Path]:
    chunks = [
        Chunk(
            chunk_id=f"{doc}_p001_c001",
            document_id=doc,
            title=f"Title {doc}",
            collection="offline",
            source_path=Path("sources") / f"{doc}.pdf",
            source_url=f"https://example.test/{doc}.pdf",
            page=1,
            page_end=1,
            text=text,
            token_count=2,
        )
        for doc in ("b", "a")
    ]
    chunks_path = root / "chunks_fixture.jsonl"
    chunks_path.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")
    ingest = {
        "parameters": {
            "tokenizer": "test",
            "chunk_size": 600,
            "chunk_overlap": 90,
            "strategy": "sections",
            "min_chunk_tokens": 0,
            "skip_patterns": [],
            "box_pattern": None,
        },
        "summary": {"documents": 2, "pages": 2, "chunks": 2, "errors": 0},
        "documents": [],
        "errors": [],
    }
    (root / "ingest_manifest_fixture.json").write_text(json.dumps(ingest), encoding="utf-8")
    index_dir = root / "index"
    save_index(index_dir, matrix, "offline-fixture", chunks_path)
    return index_dir, chunks_path


@pytest.fixture
def paths(tmp_path: Path) -> dict[str, Path]:
    index_dir, chunks_path = write_index(tmp_path, np.eye(2, 3, dtype=np.float32))
    return {
        "index": index_dir,
        "chunks": chunks_path,
        "store": tmp_path / "store" / "documents.json",
        "manifest": tmp_path / "store" / "manifest.json",
    }


def argv(paths: dict[str, Path], *extra: str) -> list[str]:
    return [
        "--index-dir",
        str(paths["index"]),
        "--store-path",
        str(paths["store"]),
        "--manifest-path",
        str(paths["manifest"]),
        *extra,
    ]


def table_rows(out: str) -> dict[str, str]:
    rows = {}
    for line in out.splitlines():
        # Rich falls back to ASCII borders when stdout is not UTF-8 (Windows pipes).
        cells = [cell.strip() for cell in re.split(r"[│|]", line.strip().strip("│┃|"))]
        if len(cells) == 2 and cells[0]:
            rows[cells[0]] = cells[1]
    return rows


def run_ok(
    paths: dict[str, Path], capsys: pytest.CaptureFixture[str], *extra: str
) -> dict[str, str]:
    main(argv(paths, *extra))
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    return table_rows(captured.out)


def test_help_lists_all_six_flags_with_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--help"])

    assert caught.value.code == 0
    out = capsys.readouterr().out
    assert "python -m mini_rag.haystack_pipeline.index_cli" in out
    for flag in FLAGS:
        assert flag in out
    assert "--identity-path" not in out
    assert "--no-rebuild" in out
    assert "overwrite" in out.lower()


def test_defaults_match_the_card() -> None:
    config = load_config(HaystackIndexConfig, [])

    assert config.index_dir == Path("index") / "text-embedding-3-small"
    assert config.chunks is None
    assert config.store_path == DEFAULT_HAYSTACK_STORE_PATH
    assert config.manifest_path == DEFAULT_HAYSTACK_MANIFEST_PATH
    assert config.duplicate_policy is DuplicatePolicy.OVERWRITE
    assert config.rebuild is False


def test_first_import_prints_five_rows_and_writes_store(
    paths: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    rows = run_ok(paths, capsys, "--rebuild")

    assert list(rows)[-5:] == [
        "Source index",
        "Store file",
        "Documents written",
        "Documents in store",
        "Manifest file",
    ]
    assert rows["Source index"] == str(paths["index"])
    assert rows["Store file"] == str(paths["store"])
    assert rows["Documents written"] == "2"
    assert rows["Documents in store"] == "2"
    assert paths["store"].is_file()
    assert paths["manifest"].is_file()


def test_second_run_on_unchanged_source_succeeds(
    paths: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    run_ok(paths, capsys)
    rows = run_ok(paths, capsys)

    assert rows["Documents written"] == "2"
    assert rows["Documents in store"] == "2"


def test_skip_policy_writes_nothing_on_repeat(
    paths: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    run_ok(paths, capsys)
    rows = run_ok(paths, capsys, "--duplicate-policy", "skip")

    assert rows["Documents written"] == "0"
    assert rows["Documents in store"] == "2"


def test_chunks_flag_reaches_the_import(
    paths: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = paths["index"] / "embedding_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["chunks_path"] = str(paths["chunks"].with_name("missing.jsonl"))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    rows = run_ok(paths, capsys, "--chunks", str(paths["chunks"]))

    assert rows["Documents in store"] == "2"


def test_missing_index_shows_red_panel_and_exits_1(
    paths: dict[str, Path], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    paths["index"] = tmp_path / "does" / "not" / "exist"

    with pytest.raises(SystemExit) as caught:
        main(argv(paths))

    assert caught.value.code == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "Error" in err
    assert not paths["store"].exists()


def test_changed_source_without_rebuild_exits_1_and_keeps_files(
    paths: dict[str, Path], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    run_ok(paths, capsys)
    before = (paths["store"].read_bytes(), paths["manifest"].read_bytes())
    write_index(tmp_path, np.eye(2, 3, dtype=np.float32), text="Changed text")

    with pytest.raises(SystemExit) as caught:
        main(argv(paths))

    assert caught.value.code == 1
    err = capsys.readouterr().err
    assert "DocumentIndexStaleError" in err
    assert "Traceback" not in err
    assert (paths["store"].read_bytes(), paths["manifest"].read_bytes()) == before


def test_rebuild_accepts_a_changed_source(
    paths: dict[str, Path], capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    run_ok(paths, capsys)
    write_index(tmp_path, np.eye(2, 3, dtype=np.float32), text="Changed text")

    rows = run_ok(paths, capsys, "--rebuild")

    assert rows["Documents in store"] == "2"


@pytest.mark.parametrize(
    "extra",
    [["--duplicate-policy", "banana"], ["--unknown-flag"], ["--rebuild=maybe"]],
    ids=["bad-policy", "unknown-flag", "bad-rebuild"],
)
def test_wrong_arguments_exit_2(
    paths: dict[str, Path], capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(argv(paths, *extra))

    assert caught.value.code == 2
    assert "usage:" in capsys.readouterr().err.lower()
    assert not paths["store"].exists()


def test_wrong_value_in_config_toml_exits_2(
    paths: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "config.toml").write_text(
        '[haystack_index]\nduplicate_policy = "banana"\n', encoding="utf-8"
    )

    with pytest.raises(SystemExit) as caught:
        main(argv(paths))

    assert caught.value.code == 2
    assert not paths["store"].exists()


def test_flag_beats_config_toml_and_config_toml_beats_default(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        '[haystack_index]\nduplicate_policy = "skip"\nstore_path = "from_toml.json"\n',
        encoding="utf-8",
    )

    from_toml = load_config(HaystackIndexConfig, [])
    from_flag = load_config(HaystackIndexConfig, ["--duplicate-policy", "fail"])

    assert from_toml.duplicate_policy is DuplicatePolicy.SKIP
    assert from_toml.store_path == Path("from_toml.json")
    assert from_toml.manifest_path == DEFAULT_HAYSTACK_MANIFEST_PATH
    assert from_flag.duplicate_policy is DuplicatePolicy.FAIL
    assert from_flag.store_path == Path("from_toml.json")


def test_python_m_runs_twice_in_a_row(paths: dict[str, Path], tmp_path: Path) -> None:
    src = str(Path(mini_rag.__file__).resolve().parents[1])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
        "HAYSTACK_TELEMETRY_ENABLED": "false",
        "DD_TRACE_ENABLED": "false",
        "COLUMNS": "200",
        # Pin both ends to UTF-8; otherwise the locale codec (cp1252 on Windows)
        # can fail on Rich box characters and leave stdout as None.
        "PYTHONIOENCODING": "utf-8",
    }
    env.pop("OPENAI_API_KEY", None)
    command = [sys.executable, "-m", "mini_rag.haystack_pipeline.index_cli", *argv(paths)]

    for _ in range(2):
        done = subprocess.run(
            command,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        rows = table_rows(done.stdout)
        assert rows["Documents in store"] == "2"


def test_manifest_records_import_settings_and_result(paths, capsys):
    legacy = paths["store"].with_name("haystack_source_identity.json")
    legacy.parent.mkdir()
    legacy.write_bytes(b"legacy")
    run_ok(paths, capsys, "--rebuild")
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["index_dir"] == str(paths["index"])
    assert manifest["store_path"] == str(paths["store"])
    assert manifest["duplicate_policy"] == "overwrite"
    assert manifest["rebuild"] is True
    assert manifest["documents_written"] == manifest["documents_in_store"] == 2
    assert manifest["source_identity"]["embedding_dimension"] == 3
    assert legacy.read_bytes() == b"legacy"


def test_equal_output_paths_rejected_without_overwriting_store(paths, capsys):
    run_ok(paths, capsys)
    before = paths["store"].read_bytes()
    aliased = {**paths, "manifest": paths["store"]}
    with pytest.raises(SystemExit) as caught:
        main(argv(aliased, "--rebuild"))
    assert caught.value.code == 1
    err = capsys.readouterr().err
    assert paths["store"].read_bytes() == before
    assert "ValueError" in err


def test_separate_output_directories_allow_same_filename(paths, capsys, tmp_path):
    paths["manifest"] = tmp_path / "metadata" / paths["store"].name
    run_ok(paths, capsys, "--rebuild")
    run_ok(paths, capsys)


def test_manifest_staging_error_preserves_both_outputs(paths, capsys, monkeypatch):
    run_ok(paths, capsys)
    before = (paths["store"].read_bytes(), paths["manifest"].read_bytes())
    from mini_rag.haystack_pipeline.components import IndexRunManifest

    def fail_manifest_serialization(*args, **kwargs):
        raise OSError("manifest staging failed")

    monkeypatch.setattr(IndexRunManifest, "model_dump_json", fail_manifest_serialization)
    with pytest.raises(SystemExit) as caught:
        main(argv(paths, "--rebuild"))
    assert caught.value.code == 1
    captured = capsys.readouterr()
    assert "manifest staging failed" in captured.err
    assert not table_rows(captured.out)
    assert (paths["store"].read_bytes(), paths["manifest"].read_bytes()) == before
