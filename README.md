# Camaratta's RAG AI Agent Bot

An educational project that shows how an AI agent uses **Retrieval-Augmented Generation (RAG)** to
answer from your own documents. It is built in **Python** with the **LangGraph** framework and uses
**PostgreSQL** as its **vector database**.

Upload your documents, ask questions in plain language, and get answers with their sources.

**[Try it live: https://camarattas-rag-ai-agent-bot.vercel.app/](https://camarattas-rag-ai-agent-bot.vercel.app/)**, with your own files, or ask about the author's experience using his resume, which is included.

![The app answering a question about the author's resume, with its sources highlighted](docs/screenshot.png)

Instead of running one fixed search per question, the agent decides what to look for, checks whether
the results are enough, searches again if they are not, and says when the documents do not contain
the answer.

## Features

- Reads PDF, Word (`.docx`), Markdown, and plain text files
- Cites the file, and the page for PDFs, behind each fact
- Splits questions with several parts and searches for each one in parallel
- Asks for clarification when a question is ambiguous
- Shows the steps the agent took, its searches, and the passages it read
- Finds passages in one language from a question in another
- Remembers the conversation, so follow-up questions work
- Keeps each visitor's documents separate and deletes them automatically

## How it works

![Uploaded files are split into chunks, turned into vectors, and stored in PostgreSQL, where the agent searches them to answer questions](docs/how-it-works.png)

The agent is a [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) graph, defined
in `docchat/graph.py`:

![The LangGraph graph: understand, search, review, and answer, with a reply node for greetings and unclear questions](docs/agent-graph.png)

| Node | What it does | Calls the AI model |
|---|---|---|
| `understand` | Turns the question into search queries, using the conversation for context | Yes |
| `search` | Finds the closest passages in PostgreSQL, at least one per file, plus the ones around them | No |
| `review` | Checks whether the passages are enough, or writes new queries | Yes |
| `answer` | Writes the answer from the passages, with sources | Yes |
| `reply` | Sends a greeting or a clarifying question written by `understand` | No |

After the second round of searches the agent always answers, so a question uses at most three calls
to the AI model.

| Part | Technology | File |
|---|---|---|
| Page | HTML, CSS, and JavaScript, with no framework | `public/` |
| API | FastAPI | `app.py` |
| Agent | LangGraph | `docchat/graph.py`, `docchat/agent.py` |
| Connection to the AI models | LangChain | `docchat/agent.py` |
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

If the Gemini model fails, for example because it is overloaded or its free quota is used up, the
agent tries a second Gemini model and then, if `OPENAI_API_KEY` is set, an OpenAI model (paid).
Set `FALLBACK_CHAT_MODELS` to choose them, separated by commas.

## See the graph in LangSmith Studio

[Studio](https://docs.langchain.com/oss/python/langgraph/studio) draws the graph, runs it step by
step, and shows the state after each node. It needs a free LangSmith account. Add to your `.env`:

```
LANGSMITH_API_KEY=your-key
```

Then run:

```bash
uv run langgraph dev --allow-blocking
```

Studio runs on a local database that contains only the sample document, and the page reloads when
you save the code. If your account is not in the default US region, also set `LANGSMITH_ENDPOINT` in
`.env` and pass `--studio-url` with your region's address.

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

A random ID in a cookie identifies each visitor, and every database query filters by it. Closing the
page does not delete anything: the files stay available in the same browser. They are deleted
together with the conversation:

- immediately, with the "Delete my files and chat now" button
- automatically, by a daily job that removes everything 24 hours after the last upload

The passages the agent reads are sent to the AI provider. On the free tier of the Gemini API, Google
may use them to improve its products, so do not upload confidential documents.

## Limitations

- Scanned PDFs are not supported, because there is no text to extract
- Spreadsheets are not supported yet
- Each file can have up to 4 MB, because of Vercel's request limit

## Roadmap

- [x] Agent with document search, sources, and conversation memory
- [x] Explicit LangGraph graph, with parallel searches and clarifying questions
- [x] Larger context around each match
- [ ] Hybrid search (meaning and keywords)
- [ ] Spreadsheets, answered with SQL
- [ ] Evaluation with a set of questions and known answers
