from uuid import uuid4

import pytest
from conftest import make_pdf

from docchat import config
from docchat.loaders import DocumentError


def test_search_finds_the_right_file_and_page(store, session):
    store.add_file(session, "animals.pdf", make_pdf("Cats sleep all day", "Dogs love long walks"))
    store.add_file(session, "food.txt", b"Bread needs flour and water")

    [best] = store.search(session, "dogs walks", limit=1)

    assert best.metadata == {"source": "animals.pdf", "page": 2}


def test_visitors_do_not_see_each_others_documents(store, session):
    store.add_file(session, "private.txt", b"private data")

    assert store.search(uuid4(), "private data") == []
    assert store.list_files(uuid4()) == []


def test_same_file_is_saved_once(store, session):
    store.add_file(session, "a.txt", b"some text")
    store.add_file(session, "a.txt", b"some text")

    assert len(store.search(session, "text")) == 1


def test_different_file_with_the_same_name_is_rejected(store, session):
    store.add_file(session, "a.txt", b"some text")

    with pytest.raises(DocumentError, match="different file with this name"):
        store.add_file(session, "a.txt", b"other text")


def test_session_limit(store, session, monkeypatch):
    monkeypatch.setattr(config, "MAX_CHUNKS_PER_SESSION", 1)
    store.add_file(session, "a.txt", b"some text")

    with pytest.raises(DocumentError, match="too much text"):
        store.add_file(session, "b.txt", b"more text")
    assert store.list_files(session) == ["a.txt"]


def test_headings_stay_with_their_text(store, session):
    sections = [f"## Topic {i}\n\n" + f"detail{i} " * 60 for i in range(5)]
    store.add_file(session, "guide.md", "\n\n".join(sections).encode())

    [best] = store.search(session, "detail3", limit=1)

    assert best.page_content.startswith("## Topic 3")


def test_only_expired_sessions_are_deleted(store, session, monkeypatch):
    store.add_file(session, "a.txt", b"some text")

    store.delete_expired_sessions()
    assert store.list_files(session) == ["a.txt"]

    monkeypatch.setattr(config, "SESSION_HOURS", 0)
    store.delete_expired_sessions()
    assert store.list_files(session) == []
