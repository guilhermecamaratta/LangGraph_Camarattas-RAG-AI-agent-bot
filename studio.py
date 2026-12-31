"""The graph as LangGraph Studio loads it. Run: uv run langgraph dev --allow-blocking

It uses a private local database, never the one of the live site.
"""

from pathlib import Path
from uuid import UUID

import pgserver

from docchat import config
from docchat.agent import create_chat_model
from docchat.embeddings import LocalEmbeddings
from docchat.graph import build_graph
from docchat.store import DocumentStore

_ROOT = Path(__file__).parent
_SESSION = UUID(int=1)

_folder = _ROOT / ".cache" / "studio-postgres"
_folder.mkdir(parents=True, exist_ok=True)
_store = DocumentStore(pgserver.get_server(_folder).get_uri(), LocalEmbeddings())
_store.delete_session(_SESSION)

graph = build_graph(create_chat_model(config.get_api_key()), _store, _SESSION, persist=False)
