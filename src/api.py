"""FastAPI backend for the Bahaa Al-Islam Android application."""

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Make src modules importable when launched from the project root.
SRC_DIR = str(Path(__file__).resolve().parent)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from answer import ask, cited_numbers  # noqa: E402
from search import DOCS  # noqa: E402


app = FastAPI(
    title="Bahaa Al-Islam API",
    description="Islamic knowledge assistant using Quran, Hadith and Seerah sources.",
    version="1.0.0",
)

# Development configuration. Restrict origins before public deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Source(BaseModel):
    number: int
    passage_id: str
    source: str
    text: str
    language: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]


@app.get("/")
def home():
    return {
        "name": "Bahaa Al-Islam API",
        "status": "running",
        "endpoints": ["/health", "/ask"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "message": "Backend is running."}


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        answer, retrieved_sources = ask(question)
    except Exception:
        # Keep internal errors and configuration details out of API responses.
        raise HTTPException(
            status_code=503,
            detail="The assistant could not generate an answer. Please try again.",
        )

    cited = cited_numbers(answer)
    sources = []

    for number, passage_id, source_name in retrieved_sources:
        if number not in cited:
            continue

        passage = DOCS.get(passage_id)
        if passage is None:
            continue

        sources.append(
            Source(
                number=number,
                passage_id=passage_id,
                source=source_name,
                text=passage["text"],
                language=passage["lang"],
            )
        )

    return AnswerResponse(
        question=question,
        answer=answer,
        sources=sources,
    )
