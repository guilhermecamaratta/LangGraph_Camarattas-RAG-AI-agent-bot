import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from test_agent import ENOUGH, plan, scripted

import app as api
from docchat import config


@pytest.fixture
def visit(store, monkeypatch):
    """Return a function that opens the app as a new visitor."""
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-key")
    monkeypatch.setattr(
        api,
        "create_chat_model",
        lambda key: scripted(plan("vacation"), ENOUGH, AIMessage("25 days")),
    )
    api.app.dependency_overrides[api.get_store] = lambda: store
    yield lambda: TestClient(api.app)
    api.app.dependency_overrides.clear()


def ask(client, question="How much vacation?"):
    response = client.post("/api/chat", json={"question": question})
    return [json.loads(line) for line in response.text.splitlines()]


def test_upload_ask_reload_and_delete(visit):
    client = visit()
    assert client.get("/api/session").json() == {"files": [], "messages": []}

    upload = client.post("/api/documents", files={"file": ("a.txt", b"25 vacation days")})
    assert upload.json() == {"files": ["a.txt"]}
    assert {event["type"] for event in ask(client)} == {"step", "search", "passages", "text"}

    assert client.get("/api/session").json() == {
        "files": ["a.txt"],
        "messages": [
            {"role": "user", "text": "How much vacation?"},
            {"role": "assistant", "text": "25 days"},
        ],
    }

    assert client.delete("/api/session").status_code == 204
    assert client.get("/api/session").json() == {"files": [], "messages": []}


def test_visitors_are_separate(visit):
    visit().post("/api/documents", files={"file": ("a.txt", b"a document")})

    assert visit().get("/api/session").json()["files"] == []


def test_daily_cleanup_deletes_only_expired_files(visit, monkeypatch):
    client = visit()
    client.post("/api/documents", files={"file": ("a.txt", b"a document")})

    assert client.get("/api/cleanup").status_code == 204
    assert client.get("/api/session").json()["files"] == ["a.txt"]

    monkeypatch.setattr(config, "SESSION_HOURS", 0)
    client.get("/api/cleanup")
    assert client.get("/api/session").json()["files"] == []


def test_session_cookie_is_protected(visit):
    cookie = visit().get("/api/session").headers["set-cookie"]

    assert "HttpOnly" in cookie
    assert "SameSite=strict" in cookie


def test_invalid_session_cookie_is_replaced(visit):
    client = visit()
    response = client.get("/api/session", headers={"cookie": "session=not-a-uuid"})

    assert response.status_code == 200
    assert "set-cookie" in response.headers


def test_unusable_file_returns_the_reason(visit):
    response = visit().post("/api/documents", files={"file": ("a.png", b"data")})

    assert response.status_code == 422
    assert "unsupported file type" in response.json()["detail"]


def test_ai_errors_do_not_leak_details(visit, monkeypatch):
    class BrokenModel(type(scripted())):
        def with_structured_output(self, *args, **kwargs):
            raise RuntimeError("request with secret-key failed")

    monkeypatch.setattr(api, "create_chat_model", lambda key: BrokenModel(messages=iter([])))

    [event] = ask(visit())

    assert event["type"] == "error"
    assert "secret-key" not in event["text"]


@pytest.mark.parametrize(
    ("error", "expected"),
    [("429 RESOURCE_EXHAUSTED", "quota"), ("503 UNAVAILABLE", "overloaded")],
)
def test_ai_errors_say_what_happened(visit, monkeypatch, error, expected):
    class FailingModel(type(scripted())):
        def with_structured_output(self, *args, **kwargs):
            raise RuntimeError(error)

    monkeypatch.setattr(api, "create_chat_model", lambda key: FailingModel(messages=iter([])))

    [event] = ask(visit())

    assert expected in event["text"]
