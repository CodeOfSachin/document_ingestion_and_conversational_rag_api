# Document Ingestion and Conversational RAG API

A FastAPI backend with two REST endpoints. Upload PDF or TXT documents, then ask questions about them across multiple chat turns. The chat endpoint also collects interview details and saves confirmed bookings.

| Endpoint | Request | Result |
| --- | --- | --- |
| `POST /documents` | Multipart form with `file` and `chunking_strategy` | `201 Created` with a document ID and chunk count |
| `POST /chat` | JSON with `message` and an optional `session_id` | A reply, session ID, document sources when cited, and a booking ID when confirmed |

## Run locally

You’ll need [uv](https://docs.astral.sh/uv/), Docker, and an [OpenAI API key](https://platform.openai.com/api-keys). The development setup uses Python 3.12. Run the commands from the directory containing `pyproject.toml`.

### 1. Install Python dependencies

```bash
uv sync
```

### 2. Start Qdrant and Redis

Create the containers on the first run.

```bash
docker run -d --name document-qdrant \
  -p 127.0.0.1:6333:6333 \
  -v qdrant_data:/qdrant/storage \
  qdrant/qdrant

docker run -d --name document-redis \
  -p 127.0.0.1:6379:6379 \
  redis:7
```

On later runs, start the existing containers with `docker start document-qdrant document-redis`. Verify that Qdrant returns JSON and Redis returns `PONG`.

```bash
curl -fsS http://127.0.0.1:6333/collections
docker exec document-redis redis-cli PING
```

### 3. Configure the environment

Create `.env` beside `pyproject.toml`, replace the OpenAI key placeholder, and add `.env` to `.gitignore`.

```dotenv
OPENAI_API_KEY=your_openai_api_key
OPENAI_CHAT_MODEL=gpt-4.1-mini
QDRANT_URL=http://127.0.0.1:6333
REDIS_URL=redis://127.0.0.1:6379/0
BOOKING_TIMEZONE=Asia/Kathmandu
```

### 4. Start FastAPI

```bash
uv run --env-file .env uvicorn app.main:app --reload
```

Open the [interactive API docs](http://127.0.0.1:8000/docs). On a fresh setup, startup creates the SQLite tables and the Qdrant collection. The default SQLite file is `data/documents.db`.

## Example requests

### Upload a document

Create a small UTF-8 TXT file to use throughout the examples.

```bash
cat > sample.txt <<'TXT'
The Palm Mind AI application deadline is 14 December 2026.

Applicants can request a seven-day extension in writing.
TXT

curl -fsS http://127.0.0.1:8000/documents \
  -F 'file=@sample.txt' \
  -F 'chunking_strategy=paragraph'
```

Use `fixed` to try the other strategy. For a PDF, replace `sample.txt` with the path to a PDF that has selectable text. PDFs containing only scanned images require OCR.

| Strategy | Behavior |
| --- | --- |
| `fixed` | Uses 100-token windows with 30-token overlap. |
| `paragraph` | Groups paragraphs up to 100 tokens and uses fixed windows for an oversized paragraph. |

Each chunk is embedded with OpenAI’s `text-embedding-3-small` and stored in Qdrant with its text, document ID, chunk index, and PDF page number when available. SQLite tracks document metadata and marks the ingestion `completed` after the vector write succeeds.

### Ask a question and a follow-up

```bash
curl -fsS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"When is the Palm Mind AI application deadline?"}'
```

Copy the `session_id` from that response into `RAG_SESSION_ID`. Reuse it for the follow-up.

```bash
RAG_SESSION_ID='paste-the-returned-session-id-here'

curl -fsS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d "{\"session_id\":\"$RAG_SESSION_ID\",\"message\":\"Can it be extended?\"}"
```

The first answer should give **14 December 2026**. The follow-up should mention the **seven-day extension** and the written request. Check that the cited source contains the uploaded document’s ID.

The custom RAG service uses Redis history to rewrite follow-ups as standalone search questions. It embeds the question, searches Qdrant for up to five chunks from completed documents, and passes those chunks to the chat model. The model answers from the retrieved text and can say when the uploaded documents lack the answer.

### Book an interview across turns

```bash
curl -fsS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"I would like to book an interview. My name is Alex."}'
```

Copy the returned `session_id` into `BOOKING_SESSION_ID` and provide the remaining details in a follow-up.

```bash
BOOKING_SESSION_ID='paste-the-returned-session-id-here'

curl -fsS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d "{\"session_id\":\"$BOOKING_SESSION_ID\",\"message\":\"My email is alex@example.com. Tomorrow at 2 pm works for me.\"}"
```

Review the summary in the configured timezone, then confirm in a separate request.

```bash
curl -fsS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d "{\"session_id\":\"$BOOKING_SESSION_ID\",\"message\":\"confirm booking\"}"
```

OpenAI extracts the booking fields, Pydantic validates them, and Redis holds the draft. The confirmation response includes a `booking_id`, and SQLite stores the scheduled time in UTC. Repeating confirmation within the same active Redis session should return the same booking ID.

## Project layout

| Module | Responsibility |
| --- | --- |
| `app/main.py` | FastAPI startup, shared clients, and router registration |
| `app/routes/documents.py` | Upload validation and ingestion flow |
| `app/routes/chat.py` | Chat session handling, RAG, and booking routing |
| `app/services/extraction.py`, `chunking.py`, `embeddings.py` | Text extraction, chunking, and OpenAI embeddings |
| `app/services/rag.py` | Standalone query rewriting, Qdrant retrieval, and answer generation |
| `app/services/booking.py` | Booking intent, field extraction, draft handling, and confirmation |
| `app/storage/chat_memory.py` | Redis conversation history, capped at 20 messages with a 24-hour inactivity expiry |
| `app/storage/qdrant.py` | Collection setup and chunk vector writes |
| `app/storage/sqlite.py` | SQLAlchemy models and writes for document metadata and interview bookings |

## Automated checks

Install the development tools and run the checks from the project root:

```bash
uv sync --group dev
uv run pytest
uv run ruff check app tests
uv run ruff format --check app tests
uv run mypy
```

The tests cover PDF/TXT uploads with both chunking strategies, metadata and vector
storage, embedding batching, Redis session history, multi-turn retrieval, booking
validation and confirmation, and API error responses. They use temporary SQLite
databases, Qdrant in memory, and fakeredis. OpenAI responses are mocked, and external
HTTP requests are blocked during tests. The tokenizer downloads its public vocabulary
on first use, then uses its local cache. No API keys or running services are required
for these checks.

Ruff checks imports, unused code, common mistakes, and formatting in `app/` and
`tests/`. Mypy runs in strict mode against `app/`. To apply formatting locally, run
`uv run ruff format app tests`.

## Verify before submission

The automated tests do not verify live services or the quality of real LLM responses.
Also check the following with the application running:

- Upload a TXT and a text-based PDF with both chunking strategies. Check that Qdrant has one point per chunk and SQLite has a matching `completed` document record.
- Ask a document question and a follow-up using the same session ID. Start a new session to verify its history is independent.
- Book an interview over several turns. Try an invalid email or past date, correct it, and confirm the booking.
- Repeat the confirmation for the same draft. Verify that SQLite has exactly one row for the returned booking ID.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Qdrant connection refused during startup | Start `document-qdrant` and check the collection URL before launching Uvicorn. |
| OpenAI credentials missing | Check that `.env` contains `OPENAI_API_KEY` and launch Uvicorn with `uv run --env-file .env`. |
| Confirmation asks you to start a booking | Reuse the session ID returned with the draft summary and check that both booking handlers use the same Redis key. |
| SQLite reports a missing column | Check which database file the app opened and migrate the existing table to match the model. Startup initializes missing tables. |
