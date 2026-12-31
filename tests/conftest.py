import re
import zlib
from uuid import UUID, uuid4

import pgserver
import pytest
from langchain_core.embeddings import Embeddings

from docchat.embeddings import DIMENSIONS
from docchat.store import DocumentStore


class WordEmbeddings(Embeddings):
    """Fast stand-in for the real model: texts that share words get similar vectors."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.01] * DIMENSIONS
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % DIMENSIONS] += 1
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


@pytest.fixture(scope="session")
def database_url(tmp_path_factory) -> str:
    """A real Postgres with pgvector, started for the tests and removed afterwards."""
    server = pgserver.get_server(tmp_path_factory.mktemp("postgres"))
    yield server.get_uri()
    server.cleanup()


@pytest.fixture(scope="session")
def store(database_url) -> DocumentStore:
    store = DocumentStore(database_url, WordEmbeddings())
    yield store
    store.close()


@pytest.fixture
def session() -> UUID:
    """A new visitor for each test, so tests can share the database."""
    return uuid4()


def make_pdf(*pages: str) -> bytes:
    """Build a minimal PDF with one line of text per page."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    body, offsets = "%PDF-1.4\n", []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    xref = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    trailer = f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF"
    return f"{body}xref\n0 {size}\n0000000000 65535 f \n{xref}{trailer}".encode("latin-1")
