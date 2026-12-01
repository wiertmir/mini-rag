import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from haystack import Document, Pipeline, component
from pydantic import BaseModel
from rich_struct import print_obj

from mini_rag.haystack_pipeline.errors import SourceIndexCorruptedError
from mini_rag.models import IngestManifestParameters
from mini_rag.storage import load_index_async


class SourceIdentity(BaseModel):
    chunks_sha256: str
    embeddings_sha256: str
    embedding_model: str
    embedding_dimension: int
    ingest_parameters: IngestManifestParameters

    @classmethod
    def from_json_data(cls, data: object) -> "SourceIdentity":
        if not isinstance(data, dict):
            raise ValueError("source identity: expected a JSON object")  # noqa: TRY004

        string_fields = ("chunks_sha256", "embeddings_sha256", "embedding_model")
        for field_name in string_fields:
            if field_name not in data:
                raise ValueError(f"{field_name}: required field is missing")
            if not isinstance(data[field_name], str):
                raise ValueError(f"{field_name}: expected a string")  # noqa: TRY004

        if "embedding_dimension" not in data:
            raise ValueError("embedding_dimension: required field is missing")
        embedding_dimension = data["embedding_dimension"]
        if (
            isinstance(embedding_dimension, bool)
            or not isinstance(embedding_dimension, int)
            or embedding_dimension <= 0
        ):
            raise ValueError("embedding_dimension: expected a positive integer")

        if "ingest_parameters" not in data:
            raise ValueError("ingest_parameters: required field is missing")
        ingest_parameters = data["ingest_parameters"]
        if not isinstance(ingest_parameters, dict):
            raise ValueError("ingest_parameters: expected a JSON object")  # noqa: TRY004

        return cls(**data)


@component
class IndexLoader:
    """Loads index chunks into haystack Documents"""

    @component.output_types(documents=list[Document], source_identity=SourceIdentity)
    def run(
        self, index_dir: Path, chunks_path: Path | None = None
    ) -> dict[str, list[Document] | SourceIdentity]:
        raise NotImplementedError(
            "IndexLoader supports async execution only; use Pipeline.run_async()."
        )

    @component.output_types(documents=list[Document], source_identity=SourceIdentity)
    async def run_async(
        self, index_dir: Path, chunks_path: Path | None = None
    ) -> dict[str, list[Document] | SourceIdentity]:
        loaded_index = await load_index_async(index_dir, chunks_path)

        if len(loaded_index.chunks) != len({chunk.chunk_id for chunk in loaded_index.chunks}):
            raise SourceIndexCorruptedError("`chunk_id` are not unique")

        if not np.isfinite(loaded_index.embeddings_matrix).all():
            raise SourceIndexCorruptedError("Embedding matrix contains NaNs or infinities")

        documents: list[Document] = []
        for chunk, row in zip(loaded_index.chunks, loaded_index.embeddings_matrix):
            documents.append(
                Document(
                    id=chunk.chunk_id,
                    content=chunk.text,
                    embedding=row.tolist(),
                    meta={
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "title": chunk.title,
                        "collection": chunk.collection,
                        "source_path": str(chunk.source_path),
                        "source_url": chunk.source_url,
                        "page": chunk.page,
                        "page_end": chunk.page_end,
                        "token_count": chunk.token_count,
                    },
                )
            )

        source_identity = SourceIdentity(
            chunks_sha256=loaded_index.embedding_manifest.chunks_sha256,
            embeddings_sha256=loaded_index.embedding_manifest.embeddings_sha256,
            embedding_model=loaded_index.embedding_manifest.model,
            embedding_dimension=loaded_index.embedding_manifest.dimension,
            ingest_parameters=loaded_index.ingest_manifest.parameters,
        )

        return {"documents": documents, "source_identity": source_identity}


@component
class TextStats:
    """Counts words and lines in text."""

    @component.output_types(
        word_count=int,
        line_count=int,
        char_count=int,
    )
    def run(self, text: str) -> dict:
        return {
            "word_count": len(text.split()),
            "line_count": len(text.strip().splitlines()),
            "char_count": len(text),
        }


multiple_whitespace_pattern = re.compile(r" +")


@component
class WhitespaceNormalizer:
    """Removes duplicate spaces"""

    @component.output_types(normalized_text=str)
    def run(self, text: str) -> dict:
        clean_text = multiple_whitespace_pattern.sub(" ", text)
        return {"normalized_text": clean_text}


def build_pipeline() -> Pipeline:
    pipeline = Pipeline()

    pipeline.add_component("text_stats", TextStats())
    pipeline.add_component("normalizer", WhitespaceNormalizer())
    pipeline.add_component("normalized_text_stats", TextStats())

    pipeline.connect("normalizer", "normalized_text_stats")
    return pipeline


def main(argv: Sequence[str] | None = None) -> None:
    text = """
Nie  losowe — dwa małe komponenty demonstracyjne  z przewidywalnym wynikiem. Na przykład pierwszy normalizuje odstępy  w tekście, drugi
dodaje stały prefiks. Bez  logiki RAG.
"""

    pipeline = build_pipeline()

    result = pipeline.run(
        data={"text_stats": {"text": text}, "normalizer": {"text": text}},
        include_outputs_from={"normalizer"},
    )

    print("\nNon-modified text:")
    print_obj(result["text_stats"])

    print("\nNormalized text:")
    print_obj(result["normalized_text_stats"])


if __name__ == "__main__":
    main()
