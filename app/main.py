from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.search import answer_question


app = FastAPI(
    title="Engineering RAG Assistant",
    version="1.0.0",
)


class QuestionRequest(BaseModel):
    question: str
    top_k: int = Field(default=10, ge=1, le=22)


@app.get("/health")
def health() -> dict:
    return {"status": "healthy"}


@app.post("/ask")
def ask(request: QuestionRequest) -> dict:
    try:
        return answer_question(
            question=request.question,
            top_k=request.top_k,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error
