import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal, Protocol

from fastapi import Depends, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.config import CHAT_MODELS
from app.rag import LLMError, RAGResult, to_payload

ModelId = Literal[tuple(CHAT_MODELS.values())]  # only models we've vetted

logger = logging.getLogger(__name__)


class AnswersQuestions(Protocol):
    """Anything with this method can back the API (the real service, or a fake in tests)."""

    async def answer(
        self,
        question: str,
        top_k: int | None = None,
        *,
        model: str | None = None,
        temperature: float | None = None,
        min_similarity: float | None = None,
    ) -> RAGResult: ...


# ---------- Schemas ----------

class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, examples=["Give education details of Rhea"])
    top_k: int | None = Field(default=None, ge=1, le=20)
    model: ModelId | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)


class Source(BaseModel):
    source: str
    page: int
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    answer: str | None
    grounded: bool = Field(description="False when no indexed content was relevant enough to answer.")
    sources: list[Source]


# ---------- App ----------

def create_app(rag: AnswersQuestions | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if rag is not None:
            app.state.rag = rag
        else:
            # Imported here so tests that inject a fake never load torch/FAISS.
            from app.config import get_settings
            from app.rag import RAGService

            app.state.rag = RAGService.from_store(get_settings())  # model + index loaded ONCE
        yield

    app = FastAPI(title="Document Q&A API", version="1.0.0", lifespan=lifespan)

    def get_rag(request: Request) -> AnswersQuestions:
        return request.app.state.rag

    RAG = Annotated[AnswersQuestions, Depends(get_rag)]

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/query", response_model=QueryResponse)
    async def query(body: QueryRequest, rag: RAG) -> QueryResponse:
        try:
            result = await rag.answer(
                body.question.strip(),
                body.top_k,
                model=body.model,
                temperature=body.temperature,
                min_similarity=body.min_similarity,
            )
        except LLMError:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The language model is unavailable. Try again.")

        if not result.grounded:
            return QueryResponse(
                answer="I couldn't find anything relevant to that in the documents. Please ask a relevant question.",
                grounded=False,
                sources=[],
            )

        return QueryResponse(**to_payload(result))

    return app


logging.basicConfig(level=logging.INFO)
app = create_app()
