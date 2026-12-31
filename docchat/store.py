"""The database: Postgres with the pgvector extension, which adds a vector type and distances.

Each visitor has a random session ID, and every query filters by it, so visitors never see each
other's documents.
"""

import hashlib
from uuid import UUID

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from docchat import config
from docchat.embeddings import DIMENSIONS
from docchat.loaders import DocumentError, load_document

# There is no vector index: a search only compares the few hundred chunks of one session, which
# is fast and exact.
_TABLES = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY,
    session_id UUID NOT NULL,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (session_id, filename)
);
CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents ON DELETE CASCADE,
    page INT,
    content TEXT NOT NULL,
    embedding VECTOR({DIMENSIONS}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document_id ON chunks (document_id);
"""


class DocumentStore:
    def __init__(self, database_url: str, embeddings: Embeddings) -> None:
        self._embeddings = embeddings
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            # Try Markdown headings first, so a heading stays with the text below it.
            separators=["\n# ", "\n## ", "\n### ", "\n\n", "\n", " ", ""],
        )
        self._pool = ConnectionPool(
            database_url,
            min_size=0,
            max_size=5,
            # The database sleeps when idle and drops its connections, so test them before use.
            check=ConnectionPool.check_connection,
            kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
            open=True,
        )
        # Stores the conversations. LangGraph manages its own tables.
        self.checkpointer = PostgresSaver(self._pool)
        self._create_tables()

    def close(self) -> None:
        self._pool.close()

    def _create_tables(self) -> None:
        with self._pool.connection() as connection:
            if connection.execute("SELECT to_regclass('chunks') AS name").fetchone()["name"]:
                return
        self.checkpointer.setup()
        with self._pool.connection() as connection:
            connection.execute(_TABLES)

    def add_file(self, session: UUID, filename: str, data: bytes) -> None:
        """Extract, split, embed, and save a file. Adding the same file twice changes nothing."""
        digest = hashlib.sha256(data).hexdigest()
        with self._pool.connection() as connection:
            existing = connection.execute(
                """SELECT filename, sha256, count(chunks.id) AS chunks
                   FROM documents LEFT JOIN chunks ON document_id = documents.id
                   WHERE session_id = %s GROUP BY documents.id""",
                (session,),
            ).fetchall()
        if any(document["sha256"] == digest for document in existing):
            return
        if any(document["filename"] == filename for document in existing):
            raise DocumentError(f"{filename}: you already added a different file with this name.")

        chunks = self._splitter.split_documents(load_document(filename, data))
        total = sum(document["chunks"] for document in existing) + len(chunks)
        if total > config.MAX_CHUNKS_PER_SESSION:
            raise DocumentError(f"{filename}: too much text. Try a shorter document.")
        vectors = self._embeddings.embed_documents([chunk.page_content for chunk in chunks])

        try:
            with self._pool.connection() as connection, connection.transaction():
                document_id = connection.execute(
                    """INSERT INTO documents (session_id, filename, sha256)
                       VALUES (%s, %s, %s) RETURNING id""",
                    (session, filename, digest),
                ).fetchone()["id"]
                connection.cursor().executemany(
                    """INSERT INTO chunks (document_id, page, content, embedding)
                       VALUES (%s, %s, %s, %s::vector)""",
                    [
                        (document_id, chunk.metadata.get("page"), chunk.page_content, str(vector))
                        for chunk, vector in zip(chunks, vectors, strict=True)
                    ],
                )
        except UniqueViolation as error:
            raise DocumentError(f"{filename}: this file is already being added.") from error

    def list_files(self, session: UUID) -> list[str]:
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT filename FROM documents WHERE session_id = %s ORDER BY id", (session,)
            ).fetchall()
        return [row["filename"] for row in rows]

    def search(
        self,
        session: UUID,
        query: str,
        limit: int = config.SEARCH_RESULTS,
        neighbors: int = config.NEIGHBOR_CHUNKS,
    ) -> list[Document]:
        """Return the chunks closest in meaning to the query, in reading order.

        The best chunk of each document is always a candidate. Otherwise, documents in the same
        language as the query would hide the ones in other languages, because their text looks
        closer to it.

        Each one comes with its neighbors, because a list or an explanation often continues in the
        next chunk, which may not resemble the query at all. `<=>` is the cosine distance.
        """
        vector = str(self._embeddings.embed_query(query))
        with self._pool.connection() as connection:
            rows = connection.execute(
                """WITH positioned AS (
                       SELECT document_id, filename, page, content,
                              embedding <=> %s::vector AS distance,
                              row_number() OVER (
                                  PARTITION BY document_id ORDER BY chunks.id
                              ) AS place
                       FROM chunks JOIN documents ON documents.id = document_id
                       WHERE session_id = %s
                   ), ranked AS (
                       SELECT document_id, place, distance,
                              row_number() OVER (ORDER BY distance) AS rank,
                              row_number() OVER (
                                  PARTITION BY document_id ORDER BY distance
                              ) AS rank_in_document
                       FROM positioned
                   ), best AS (
                       SELECT document_id, place FROM ranked
                       WHERE rank <= %s OR rank_in_document = 1
                       ORDER BY distance LIMIT %s
                   )
                   SELECT filename, page, content FROM positioned
                   WHERE EXISTS (
                       SELECT 1 FROM best
                       WHERE best.document_id = positioned.document_id
                         AND abs(best.place - positioned.place) <= %s
                   )
                   ORDER BY document_id, place""",
                (vector, session, limit, 2 * limit, neighbors),
            ).fetchall()
        return [
            Document(row["content"], metadata={"source": row["filename"], "page": row["page"]})
            for row in rows
        ]

    def delete_session(self, session: UUID) -> None:
        """Delete the documents and the conversation of a visitor."""
        self.checkpointer.delete_thread(str(session))
        with self._pool.connection() as connection:
            connection.execute("DELETE FROM documents WHERE session_id = %s", (session,))

    def delete_expired_sessions(self) -> None:
        with self._pool.connection() as connection:
            rows = connection.execute(
                """SELECT session_id FROM documents GROUP BY session_id
                   HAVING max(created_at) < now() - make_interval(hours => %s)""",
                (config.SESSION_HOURS,),
            ).fetchall()
        for row in rows:
            self.delete_session(row["session_id"])
