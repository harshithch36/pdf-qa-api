# PDF Question-Answering API

A REST API (FastAPI) that lets users upload PDF documents and ask natural-language
questions answered **strictly** from the uploaded content, with page-level source
citations. Built with local/free components end-to-end — no paid API keys required.

## Architecture

```
                ┌────────────┐
  PDF upload -> │ pypdf +    │ -> page-level text
                │ OCR (opt.) │
                └─────┬──────┘
                      │ chunk (1000 chars, 150 overlap)
                      v
                ┌────────────┐
                │ Sentence-   │  local embedding model
                │ Transformers│  (all-MiniLM-L6-v2)
                └─────┬──────┘
                      v
                ┌────────────┐
                │  ChromaDB   │  local, persisted vector store
                └─────┬──────┘
                      │ top-k similarity search (per question)
                      v
                ┌────────────┐
Question ------>│  LLM        │ -> grounded answer + page sources
                │ (Groq/Ollama)│  (context-only system prompt)
                └────────────┘
```

**Why these choices:**
- **FastAPI**: async, auto-generated OpenAPI docs, strong typing via Pydantic.
- **ChromaDB**: embedded/local vector DB — zero infra to stand up, persists to disk,
  swappable later for a hosted vector DB (Milvus/Pinecone) without touching business logic.
- **sentence-transformers (all-MiniLM-L6-v2)**: runs fully locally, free, no API key,
  good quality/speed trade-off for retrieval.
- **LLM provider abstraction** (`app/llm_service.py`): supports **Groq** (free hosted
  API, fast Llama 3.1 inference) and **Ollama** (fully local, zero API keys at all).
  Switch with one env var — no code changes.
- **Grounded answering**: the system prompt instructs the model to answer only from
  retrieved context and to explicitly say it cannot answer if the context doesn't
  contain the information — this is enforced at the prompt level, not just requested.

## Project Structure

```
app/
  main.py            FastAPI routes: upload, ask, ask/stream, list, delete
  config.py          Env-driven settings
  models.py          Pydantic request/response schemas
  pdf_processor.py   Text extraction (pypdf) + OCR fallback (pytesseract) + chunking
  vector_store.py    ChromaDB wrapper (embedding + similarity search)
  llm_service.py     Groq / Ollama provider abstraction, incl. streaming
  auth.py            Optional X-API-Key header auth
  logging_config.py  Structured logging setup
tests/test_api.py    Unit tests (LLM mocked, run offline)
sample_pdfs/         Sample PDF for manual testing
Dockerfile
docker-compose.yml
.env.example
```

## Setup (macOS)

### Option A — Docker (recommended, matches the assignment's mandatory Dockerfile)

1. Install [Docker Desktop for Mac](https://www.docker.com/products/docker-desktop/) and start it.
2. Get a **free** Groq API key (no credit card): https://console.groq.com → API Keys → Create.
3. In the project folder:
   ```bash
   cp .env.example .env
   # open .env and paste your key into GROQ_API_KEY=
   ```
4. Build and run:
   ```bash
   docker compose up --build
   ```
5. API is live at `http://localhost:8000`. Interactive docs: `http://localhost:8000/docs`.

### Option B — Run natively with Python (useful for development)

Requires Python 3.11+ (`brew install python@3.11` if needed).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# OCR support (optional, only needed for scanned PDFs):
brew install poppler tesseract

cp .env.example .env   # then add your GROQ_API_KEY

uvicorn app.main:app --reload --port 8000
```

### Option C — Fully local LLM, zero API keys (Ollama)

If you don't want to sign up for anything at all:

```bash
brew install ollama
ollama serve            # in one terminal
ollama pull llama3.2    # in another terminal, one-time download
```
Then in `.env`:
```
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```
Run the app as in Option B. (Embeddings/retrieval are already 100% local either way —
only the answer-generation step needs an LLM provider.)

## API Documentation

Interactive Swagger UI: `GET /docs`. Summary:

| Endpoint | Method | Description |
|---|---|---|
| `/documents/upload` | POST | Upload a PDF (multipart `file` field). Extracts, chunks, embeds, indexes it. |
| `/documents` | GET | List all uploaded documents with status/page/chunk counts. |
| `/documents/{id}` | DELETE | Remove a document and its vectors. |
| `/ask` | POST | `{"question": "...", "document_id": "optional", "session_id": "optional"}` → `{"answer", "sources", "answerable"}` |
| `/ask/stream` | POST | Same input, streams the answer as plain text tokens. |
| `/health` | GET | Liveness check. |

Example:
```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@sample_pdfs/sample_policy.pdf"

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the eligibility criteria?"}'
```
Response:
```json
{
  "answer": "Employees are eligible for paid leave after completing 90 days of continuous employment. Interns and contractors are not eligible.",
  "sources": [{"page": 2, "document_id": "...", "filename": "sample_policy.pdf", "snippet": "..."}],
  "answerable": true
}
```

Omit `document_id` to search across **all** uploaded documents at once (multi-document
support). Pass the same `session_id` across calls to get conversational follow-ups
(e.g. "What about contractors?" after the eligibility question above).

## Authentication (optional, bonus)

Set `API_KEY` in `.env` to require clients to send `X-API-Key: <value>` on every
request. Leave it blank to disable auth for local development.

## Running Tests

```bash
pytest -v
```
Tests mock the LLM call so they run fully offline without any API key.

## Assumptions Made

- "Strictly based on the uploaded content" is enforced via a restrictive system
  prompt plus explicit `answerable` flag in the response (rather than fine-tuning
  or hard-coded regex filtering).
- Retrieval is per-question top-k (default 5) chunk similarity search; no
  reranking step is included by default given free-tier latency constraints, but
  the code is structured so a cross-encoder rerank step could be inserted between
  `vector_store.query()` and `llm_service.answer()`.
- Document metadata is stored in a simple JSON file for this assignment's scope;
  see Future Improvements for a real DB.
- Scanned PDFs are supported via Tesseract OCR fallback triggered per-page when
  extracted text is near-empty.
- Conversation history is kept in-memory per `session_id` and is not persisted
  across server restarts.

## Production-Readiness Considerations / Future Improvements

- Swap the JSON metadata store for Postgres/SQLite with an ORM (SQLAlchemy).
- Move conversation history to Redis for multi-instance deployments.
- Add a reranking step (e.g. a cross-encoder) between retrieval and generation
  for better precision on longer documents.
- Add request-level rate limiting and structured JSON logging for observability.
- Background/async document processing (Celery or FastAPI `BackgroundTasks`) so
  `/documents/upload` returns immediately for large PDFs instead of blocking.
- Deploy target: containerized on any cloud (Cloud Run / ECS / Azure Container
  Apps); ChromaDB would move to a managed vector DB for horizontal scale.
- Add per-user auth (JWT) instead of a single shared API key.
- Add integration tests that exercise the full pipeline against a real (small)
  LLM call in CI, gated behind a secret.
