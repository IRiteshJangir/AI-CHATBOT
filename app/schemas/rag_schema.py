
from typing import Optional
from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=3,
        description="Question about PDF documents"
    )

    top_k: int = Field(
        default=4,
        ge=1,
        le=10
    )

    source: Optional[str] = None


class SourceInfo(BaseModel):

    file: str
    page: int
    distance: float


class QuestionResponse(BaseModel):

    status: str
    question: str
    answer: str
    sources: list[SourceInfo]
