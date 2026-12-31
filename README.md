# Camaratta's RAG AI Agent Bot

An educational project that shows how an AI agent uses **Retrieval-Augmented Generation (RAG)** to
answer from your own documents. It is built in **Python** with the **LangGraph** framework and uses
**PostgreSQL** as its **vector database**.

Upload your documents, ask questions in plain language, and get answers with their sources.

**[Try it live](https://camarattas-rag-ai-agent-bot.vercel.app)**, with your own files or the sample document.

![The app answering a question about a sample employee handbook, with its sources highlighted](docs/screenshot.png)

Instead of running one fixed search per question, an AI agent decides what to look for. It can
rephrase the query, search again when the results are not enough, and say when the documents do not
contain the answer.

## Features

- Reads PDF, Word (`.docx`), Markdown, and plain text files
- Cites the file, and the page for PDFs, behind each fact
- Shows the searches the agent made and the passages it read
- Finds passages in one language from a question in another
- Remembers the conversation, so follow-up questions work
- Keeps each visitor's documents separate and deletes them after 24 hours

## How it works

```mermaid
flowchart LR
    A[Uploaded file] --> B[Extract text] --> C[Split into chunks] --> D[Turn into vectors]
    D --> E[(Postgres<br/>with pgvector)]
    Q[Question] --> F{Agent}
    F -- search query --> E
    E -- passages --> F
    F --> R[Answer with sources]
```

| Part | Technology | File |
|---|---|---|
| Page | HTML, CSS, and JavaScript, with no framework | `public/` |
| API | FastAPI | `app.py` |
| Agent | LangChain and LangGraph | `docchat/agent.py` |
| Vector database and conversations | Postgres with pgvector | `docchat/store.py` |
| Embeddings | multilingual-e5-small, on the server's CPU | `docchat/embeddings.py` |
| File parsing | pypdf and python-docx | `docchat/loaders.py` |
| Language model | Google Gemini or OpenAI | `docchat/config.py` |

The server keeps nothing in memory between requests: documents and conversations live in Postgres.
This is what lets the app run on serverless platforms such as Vercel.

## Run it locally

You need [uv](https://docs.astral.sh/uv/) and a
[Google AI Studio API key](https://aistudio.google.com/apikey). Create a `.env` file:

```
GOOGLE_API_KEY=your-key
```

Then start the app and open http://localhost:8000:

```bash
uv sync
uv run python dev.py
```

You don't need to install a database. The script starts a private Postgres and keeps its data in the
`.cache` folder. The first start also downloads the embedding model, about 130 MB.

To use OpenAI instead of Gemini:

```
CHAT_MODEL=openai:gpt-6-luna
OPENAI_API_KEY=your-key
```

## Deploy to Vercel

1. Import this repository in Vercel.
2. Create a Postgres database on [Neon](https://neon.com) and copy its pooled connection string.
3. In **Settings > Environment Variables**, add that string as `DATABASE_URL`, along with the same AI
   variables as in your `.env` file.
4. Redeploy. The app creates its tables on the first visit.

## Tests

```bash
uv run pytest
uv run ruff check .
```

The tests use a real Postgres, started automatically, and replace the AI models with fakes, so they
need no API key.

## Privacy

Files and conversations are deleted 24 hours after the last upload, the next time someone uploads a file to the
app, or immediately with the "Delete my files and chat" button. The passages the agent reads are
sent to the AI provider. On the free tier of the Gemini API, Google may use them to improve its
products, so do not upload confidential documents.

## Limitations

- Scanned PDFs are not supported, because there is no text to extract
- Spreadsheets are not supported yet
- Each file can have up to 4 MB, because of Vercel's request limit

## Roadmap

- [x] Agent with document search, sources, and conversation memory
- [ ] Hybrid search (meaning and keywords) and larger context around each match
- [ ] Clarifying questions and splitting complex questions into parts
- [ ] Spreadsheets, answered with SQL
- [ ] Evaluation with a set of questions and known answers

## Credits

Inspired by [Agentic RAG for Dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies) by
Giovanni Pasqualino.
