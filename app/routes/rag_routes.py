
from fastapi import APIRouter, HTTPException

from app.schemas.rag_schema import (
    QuestionRequest,
    QuestionResponse
)

from app.services.rag_service import ask_rag_question


router = APIRouter(
    prefix="/api/v1/rag",
    tags=["RAG"]
)


@router.post(
    "/ask",
    response_model=QuestionResponse
)
def ask_question(request: QuestionRequest):

    try:

        result = ask_rag_question(
            question=request.question,
            top_k=request.top_k,
            source=request.source
        )

        return {
            "status": "success",
            "question": request.question,
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"RAG processing failed: {str(error)}"
        )
