import os
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StrictInt

from property_agent.service import Turn, step
from rag.service import answer
from rag.routes import router
from ranking.model import NextItem, sessions

app = FastAPI(title="Applied AI portfolio", version="1.0")
app.include_router(router)
ranker = NextItem(sessions(count=1000))


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500, pattern=r"\S")


class History(BaseModel):
    items: list[StrictInt] = Field(max_length=100)
    k: int = Field(5, ge=1, le=30, strict=True)


@app.post("/ask")
def ask(body: Question):
    try:
        return answer(body.question, os.getenv("OLLAMA_MODEL", ""))
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
        raise HTTPException(502, "Local model unavailable or invalid output") from exc


@app.post("/properties")
def properties(body: Turn):
    return step(body)


@app.post("/recommend")
def recommend(body: History):
    return {"items": ranker.recommend(body.items, body.k)}
