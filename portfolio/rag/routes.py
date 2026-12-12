import os

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from rag.engine import Engine

router = APIRouter(prefix="/v2", tags=["AI-001"])
dsn = os.getenv("AI001_DSN")
store = None
database_errors = (LookupError,)
if dsn:
    from rag.postgres import Postgres, psycopg
    store = Postgres(dsn)
    database_errors += (psycopg.Error,)
engine = Engine(store=store)


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=500, pattern=r"\S")


@router.post("/ask")
def ask(query: Query):
    try:
        return engine.ask(query.question, os.getenv("OLLAMA_MODEL", ""))
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
        raise HTTPException(502, "Model unavailable or invalid response") from exc
    except database_errors as exc:
        raise HTTPException(503, "Index unavailable") from exc


@router.get("/corpus")
def corpus():
    return {"snapshot": engine.version, "passages": engine.docs}
