"""Command line utilities to manage our Haystack document index"""

import argparse
import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path

import rich_struct.log
from haystack.core.errors import PipelineRuntimeError
from haystack.document_stores.types import DuplicatePolicy
from pydantic import Field
from pydantic_settings import CliImplicitFlag, SettingsConfigDict
from rich.console import Console
from rich.table import Table

from mini_rag.config import DEFAULT_EMBEDDING_MODEL, Config, HelpFormatter, load_config
from mini_rag.haystack_pipeline.indexing import (
    DEFAULT_HAYSTACK_STORE_PATH,
    DEFAULT_SOURCE_IDENTITY_PATH,
    import_index_data_async,
)
from mini_rag.helpers import ErrorHandler


# Kept out of config.py so other commands do not import Haystack.
class HaystackIndexConfig(Config):
    model_config = SettingsConfigDict(toml_table_header=("haystack_index",))

    index_dir: Path = Field(
        default=Path("index") / DEFAULT_EMBEDDING_MODEL,
        description="directory for the index and manifest",
    )
    chunks: Path | None = Field(
        default=None,
        description="Use that chunks file, instead of defined by index manifest",
    )
    store_path: Path = Field(
        default=DEFAULT_HAYSTACK_STORE_PATH,
        description="The file where the content of Haystack document store is stored",
    )
    identity_path: Path = Field(
        default=DEFAULT_SOURCE_IDENTITY_PATH,
        description="File recording the source index the store was built from",
    )
    duplicate_policy: DuplicatePolicy = Field(
        default=DuplicatePolicy.OVERWRITE,
        description="How to behave when importing chunks with already existing ids",
    )
    rebuild: CliImplicitFlag[bool] = Field(
        default=False, description="If true, import would overwrite existing documents"
    )


async def _run_async(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m mini_rag.haystack_pipeline.index_cli",
        description=__doc__,
        formatter_class=HelpFormatter,
        allow_abbrev=False,
    )

    config = load_config(HaystackIndexConfig, argv, parser)
    rich_struct.log.configure(console=False, file=config.log_folder)

    haystack_logger = logging.getLogger("haystack")
    previous_level = haystack_logger.level
    haystack_logger.setLevel(logging.ERROR)
    try:
        result = await import_index_data_async(
            index_dir=config.index_dir,
            chunks_path=config.chunks,
            document_path=config.store_path,
            identity_path=config.identity_path,
            duplicate_policy=config.duplicate_policy,
            rebuild=config.rebuild,
        )
    finally:
        haystack_logger.setLevel(previous_level)

    table = Table(header_style="bold cyan")
    table.add_column("Setting")
    table.add_column("Value")
    table.add_row("Source index", str(config.index_dir))
    table.add_row("Store file", str(config.store_path))
    table.add_row("Documents written", str(result.documents_written))
    table.add_row("Documents in store", str(result.final_doc_number))
    Console().print(table)


def main(argv: Sequence[str] | None = None) -> None:
    with ErrorHandler(OSError, ValueError, PipelineRuntimeError):
        asyncio.run(_run_async(argv))


# Separate module: running indexing.py with python -m loads it twice (two SourceIdentity classes).

if __name__ == "__main__":
    main()
