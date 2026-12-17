from typing import Literal, Sequence

import rich_struct.log
from pydantic import BaseModel, ConfigDict

from mini_rag.errors import ComparisonMismatchError, MismatchDetail
from mini_rag.evaluation_artifacts import EvaluationRun
from mini_rag.models import Question

logger = rich_struct.log.get_logger()


class ComparisonNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    kind: Literal["allowed", "unverified"]
    reference: str
    candidate: str
    reason: str


def check_comparable(
    reference: EvaluationRun,
    candidate: EvaluationRun,
    questions: Sequence[Question],
    dataset_sha256: str,
) -> list[ComparisonNote]:
    mismatches: list[MismatchDetail] = []
    result: list[ComparisonNote] = []

    return result
