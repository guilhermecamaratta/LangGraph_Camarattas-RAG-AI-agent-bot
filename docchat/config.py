"""Settings in one place. Values that change per deployment come from the environment."""

import os

from dotenv import load_dotenv

load_dotenv()

# "provider:model", the format LangChain's init_chat_model expects. To use OpenAI instead, set this
# to "openai:<model>" and provide OPENAI_API_KEY.
CHAT_MODEL = os.getenv("CHAT_MODEL", "google_genai:gemini-3.5-flash-lite")
# Tried in this order when CHAT_MODEL fails, for example when the provider is overloaded or its
# quota is used up. A model whose provider has no API key is skipped. Empty disables them.
FALLBACK_CHAT_MODELS = os.getenv(
    "FALLBACK_CHAT_MODELS",
    "google_genai:gemini-3.1-flash-lite,openai:gpt-6-luna"
    if CHAT_MODEL.startswith("google_genai:")
    else "",
)

_API_KEYS = {"google_genai": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}

# Chunks are measured in characters. The embedding model reads up to 512 tokens.
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
SEARCH_RESULTS = 4
NEIGHBOR_CHUNKS = 1

# Vercel rejects requests above 4.5 MB, so files must stay a little under that.
MAX_FILE_MB = 4
MAX_CHUNKS_PER_SESSION = 1000

# Limits of the agent. Each question uses at most MAX_SEARCH_ROUNDS + 1 calls to the AI model.
MAX_QUERIES = 3
MAX_SEARCH_ROUNDS = 2
HISTORY_MESSAGES = 10

# Documents and conversations are deleted after this time.
SESSION_HOURS = 24


def get_api_key(model: str | None = None) -> str | None:
    """Return the key of the provider of `model`, which is CHAT_MODEL by default."""
    provider = (model or CHAT_MODEL).partition(":")[0]
    return os.getenv(_API_KEYS[provider]) or None


def get_database_url() -> str | None:
    return os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL") or None
