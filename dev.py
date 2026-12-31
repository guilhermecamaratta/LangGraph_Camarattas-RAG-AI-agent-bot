"""Runs the app on your computer: uv run python dev.py

On Vercel, the page comes from its CDN and the database from Neon. This script replaces both. If
DATABASE_URL is not set, it starts a private Postgres and keeps its data in the .cache folder.
"""

import os
from pathlib import Path

import pgserver
import uvicorn
from fastapi.staticfiles import StaticFiles

from app import app
from docchat import config

if __name__ == "__main__":
    if not config.get_database_url():
        folder = Path(__file__).parent / ".cache" / "postgres"
        folder.mkdir(parents=True, exist_ok=True)
        database = pgserver.get_server(folder)
        os.environ["DATABASE_URL"] = database.get_uri()
    app.mount("/", StaticFiles(directory="public", html=True))
    uvicorn.run(app, port=int(os.getenv("PORT", "8000")))
