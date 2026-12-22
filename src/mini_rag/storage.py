import tempfile
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Final, NamedTuple

import aiofiles
import numpy as np
import rich_struct.log
from numpy.typing import NDArray
from pydantic import ValidationError

from mini_rag.errors import (
    ChunkParseError,
    ChunkValidationError,
    DimensionMismatchError,
    IndexAndChunksNotSyncError,
    StaleIndexError,
)
from mini_rag.hashing import calculate_file_sha
from mini_rag.ingest import load_ingest_manifest
from mini_rag.models import Chunk, EmbeddingManifest, IngestManifest
from mini_rag.paths import portable_path

EMBEDDINGS_FILENAME: Final[str] = "embeddings.npy"
EMBEDDINGS_MANIFEST_FILENAME: Final[str] = "embedding_manifest.json"

logger = rich_struct.log.get_logger()


class LoadedIndex(NamedTuple):
    embeddings_matrix: NDArray[np.float32]
    chunks: Sequence[Chunk]
    ingest_manifest: IngestManifest
    embedding_manifest: EmbeddingManifest


async def load_embedding_manifest_async(index_dir: Path) -> EmbeddingManifest:
    index_dir = portable_path(index_dir)
    manifest_path = index_dir / EMBEDDINGS_MANIFEST_FILENAME
    logger.info("Loading embeddings manifest from {}", manifest_path)
    async with aiofiles.open(manifest_path, mode="r", encoding="utf-8") as file:
        json_string = await file.read()
    return EmbeddingManifest.model_validate_json(json_string)


async def try_load_embeddings_and_manifest_async(
    index_dir: Path, chunks_path: Path | None = None
) -> tuple[NDArray[np.float32], EmbeddingManifest] | None:
    try:
        return await load_embeddings_and_manifest_async(index_dir, chunks_path)
    except (EOFError, OSError, ValueError) as ex:
        logger.warning(str(ex))
        return None


async def load_index_async(index_dir: Path, chunks_path: Path | None = None) -> LoadedIndex:
    embeddings, embedding_manifest = await load_embeddings_and_manifest_async(
        index_dir, chunks_path
    )

    chunks_path = chunks_path or embedding_manifest.chunks_path
    chunks = await read_chunk_list_async(chunks_path)
    if embeddings.shape[0] != len(chunks):
        raise IndexAndChunksNotSyncError(
            f"Index has {embeddings.shape[0]} rows, but chunks have {len(chunks)} records"
        )

    ingest_manifest_name = f"ingest_manifest{chunks_path.stem.removeprefix('chunks')}.json"
    ingest_manifest = load_ingest_manifest(chunks_path.with_name(ingest_manifest_name))

    return LoadedIndex(embeddings, chunks, ingest_manifest, embedding_manifest)


async def load_embeddings_and_manifest_async(
    index_dir: Path, chunks_path: Path | None = None
) -> tuple[NDArray[np.float32], EmbeddingManifest]:
    index_dir = portable_path(index_dir)
    manifest = await load_embedding_manifest_async(index_dir)

    chunks_path = chunks_path or manifest.chunks_path
    chunks_sha = calculate_file_sha(chunks_path)
    if chunks_sha != manifest.chunks_sha256:
        raise StaleIndexError(
            "Stale index. Chunks file SHA256 doesn't match value stored in manifest. Re-run embed"
        )

    embeddings_path = index_dir / EMBEDDINGS_FILENAME
    embeddings_sha = calculate_file_sha(embeddings_path)
    if embeddings_sha != manifest.embeddings_sha256:
        raise StaleIndexError(
            "Stale index. Embeddings numpy's matrix SHA256 doesn't match value stored in manifest. Re-run embed"
        )

    logger.info("Loading normalized embeddings from {}", embeddings_path)
    embeddings: NDArray[np.float32] = np.load(embeddings_path)

    if embeddings.dtype != np.dtype(np.float32):
        raise ValueError(f"Expected float32 matrix, got {embeddings.dtype}")

    if embeddings.shape != (manifest.records, manifest.dimension):
        raise DimensionMismatchError(
            f"Embeddings shape: {embeddings.shape}, where manifest specifies {(manifest.records, manifest.dimension)}"
        )

    return (embeddings, manifest)


def save_index(
    output_dir: Path,
    matrix: NDArray[np.float32],
    model: str,
    chunks_path: Path,
) -> EmbeddingManifest:
    """Remove the old manifest before rewriting the index; write the new one last."""
    if not isinstance(matrix, np.ndarray):
        raise TypeError(f"Expected a NumPy array, got {type(matrix).__name__}")

    if matrix.dtype != np.dtype(np.float32):
        raise TypeError(f"Expected float32 matrix, got {matrix.dtype}")

    output_dir = portable_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = output_dir / EMBEDDINGS_FILENAME
    manifest_path = output_dir / EMBEDDINGS_MANIFEST_FILENAME
    manifest_path.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix=".embeddings-", dir=output_dir) as temp_dir:
        temp_embeddings_path = Path(temp_dir) / EMBEDDINGS_FILENAME
        logger.info("Saving embeddings matrix to {}. Size={}", embeddings_path, matrix.shape)
        np.save(temp_embeddings_path, matrix)

        manifest = EmbeddingManifest(
            model=model,
            dimension=matrix.shape[1],
            records=matrix.shape[0],
            chunks_path=chunks_path,
            chunks_sha256=calculate_file_sha(chunks_path),
            embeddings_sha256=calculate_file_sha(temp_embeddings_path),
        )
        temp_embeddings_path.replace(embeddings_path)

    logger.info("Saving embeddings manifest to {}", manifest_path)
    manifest_path.write_text(manifest.model_dump_json(indent=2))

    return manifest


async def read_chunks_async(path: Path) -> AsyncIterator[Chunk]:
    """Read chunks, raising a ChunkReadError with the failing line number."""
    logger.info("Reading chunks from {}", path)
    async with aiofiles.open(path, encoding="utf-8") as file:
        line_no = 0
        async for line in file:
            line_no += 1
            if line:
                try:
                    chunk = Chunk.model_validate_json(line)
                except ValidationError as exc:
                    if any(error["type"] == "json_invalid" for error in exc.errors()):
                        raise ChunkParseError(path, line_no, f"Invalid JSON: {exc}") from exc
                    raise ChunkValidationError(path, line_no, f"Invalid chunk: {exc}") from exc
                yield chunk


async def read_chunk_list_async(path: Path) -> list[Chunk]:
    return [chunk async for chunk in read_chunks_async(path)]
