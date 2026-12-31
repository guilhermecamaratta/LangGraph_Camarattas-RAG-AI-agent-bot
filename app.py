"""The web API. Vercel serves the page itself from the `public` folder.

Run it locally with: uv run python dev.py
"""

import json
import logging
import os
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Cookie, Depends, FastAPI, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from docchat import config
from docchat.agent import DocumentAgent, create_chat_model
from docchat.embeddings import LocalEmbeddings
from docchat.loaders import DocumentError
from docchat.store import DocumentStore

SAMPLE = Path(__file__).parent / "samples" / "guilherme_camaratta_resume.md"
logger = logging.getLogger(__name__)
_store_lock = Lock()

app = FastAPI(title="Camaratta's RAG AI Agent Bot", docs_url=None, redoc_url=None, openapi_url=None)


@lru_cache
def _create_store() -> DocumentStore:
    url = config.get_database_url()
    if not url:
        raise RuntimeError("Set DATABASE_URL to a Postgres database.")
    return DocumentStore(url, LocalEmbeddings())


def get_store() -> DocumentStore:
    """Created on the first request and reused while this server instance is alive."""
    # Without the lock, simultaneous first requests would each load the model.
    with _store_lock:
        return _create_store()


def get_session(response: Response, session: Annotated[str | None, Cookie()] = None) -> UUID:
    """Identify the visitor by a random ID in a cookie that scripts and other sites cannot use."""
    try:
        return UUID(session)
    except (TypeError, ValueError):
        new_session = uuid4()
        response.set_cookie(
            "session",
            str(new_session),
            max_age=config.SESSION_HOURS * 3600,
            httponly=True,
            samesite="strict",
            secure="VERCEL" in os.environ,
        )
        return new_session


def get_agent(store: "Store", session: "Session") -> DocumentAgent:
    api_key = config.get_api_key()
    if not api_key:
        raise HTTPException(503, "The server has no AI provider key configured.")
    return DocumentAgent(create_chat_model(api_key), store, session)


Store = Annotated[DocumentStore, Depends(get_store)]
Session = Annotated[UUID, Depends(get_session)]
Agent = Annotated[DocumentAgent, Depends(get_agent)]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.get("/api/session")
def read_session(store: Store, session: Session, agent: Agent) -> dict:
    return {"files": store.list_files(session), "messages": agent.history()}


@app.delete("/api/session", status_code=204)
def delete_session(store: Store, session: Session) -> None:
    store.delete_session(session)


@app.post("/api/documents")
def add_document(file: UploadFile, store: Store, session: Session) -> dict:
    return _add_file(store, session, Path(file.filename or "file").name, file.file.read())


@app.post("/api/sample")
def add_sample(store: Store, session: Session) -> dict:
    return _add_file(store, session, SAMPLE.name, SAMPLE.read_bytes())


def _add_file(store: DocumentStore, session: UUID, filename: str, data: bytes) -> dict:
    store.delete_expired_sessions()
    try:
        store.add_file(session, filename, data)
    except DocumentError as error:
        raise HTTPException(422, str(error)) from error
    return {"files": store.list_files(session)}


@app.get("/api/cleanup", status_code=204)
def clean_up(store: Store) -> None:
    """Called once a day by Vercel (see vercel.json). It only deletes what has expired."""
    store.delete_expired_sessions()


def _describe_failure(error: Exception) -> str:
    """Tell the visitor why there is no answer, without repeating the error itself."""
    details = str(error)
    if "RESOURCE_EXHAUSTED" in details or "429" in details:
        return "The free quota of the AI service is used up for now. Please try again later."
    if "UNAVAILABLE" in details or "503" in details:
        return "The AI model is overloaded right now. Please try again in a moment."
    return "The AI service could not answer. Please try again."


@app.post("/api/chat")
def chat(body: Question, agent: Agent) -> StreamingResponse:
    """Stream the answer as one JSON object per line."""

    def stream() -> Iterator[str]:
        try:
            for event in agent.ask(body.question):
                yield json.dumps(event) + "\n"
        except Exception as error:
            # The details go to the server log only: they could include private data.
            logger.exception("The agent failed to answer")
            yield json.dumps({"type": "error", "text": _describe_failure(error)}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")
