# FinDoc AI

A RAG (Retrieval-Augmented Generation) web app that lets you chat with any financial statement PDF using OpenAI and ChromaDB — served entirely from a single Flask server.

---

## Features

- **Drag & drop PDF upload** with live indexing progress
- **Vector search** via ChromaDB with cosine similarity
- **Streaming chat** — answers appear token by token
- **Source page badges** on every response so you know exactly where the answer came from
- **Conversation memory** — follow-up questions work naturally
- **Persistent vector store** — embeddings survive server restarts, no re-indexing needed
- **Suggested questions** auto-populate after indexing
- **Custom base URL** support for OpenAI-compatible proxy endpoints

---

## Project Structure

```
findoc-ai/
├── app.py                  # Flask server — API routes + renders the UI
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Full frontend (HTML / CSS / JS)
├── uploads/                # Uploaded PDFs — auto-created on first run
└── chroma_db/              # Persisted vector store — auto-created on first run
```

---

## Tech Stack

| Layer      | Technology                      |
|------------|---------------------------------|
| Backend    | Python · Flask                  |
| Frontend   | Vanilla HTML · CSS · JavaScript |
| LLM        | OpenAI `gpt-4o-mini`            |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector DB  | ChromaDB (local, persistent)    |
| PDF Parser | pypdf                           |

### Why these models?

**`text-embedding-3-small`** — 1536-dimension embeddings, fast and cost-efficient. More than sufficient for structured financial documents like balance sheets and income statements. `text-embedding-3-large` would cost ~6× more with negligible accuracy improvement for this use case.

**`gpt-4o-mini`** — Excellent numerical reasoning and markdown table generation at a fraction of GPT-4o cost. Upgrade to `gpt-4o` only if you need complex cross-document analysis or very long chains of financial reasoning.

---

## Quickstart

### 1. Clone / download the project

```bash
git clone https://github.com/your-username/findoc-ai.git
cd findoc-ai
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the server

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## Usage

1. **Drop your PDF** into the upload zone in the left sidebar (or click to browse)
2. **Enter your OpenAI API key** (`sk-…`)
3. Optionally enter a **Base URL** if you use an OpenAI-compatible proxy
4. Click **Analyse Document** — the document is extracted, chunked, embedded, and stored in ChromaDB
5. **Ask questions** in the chat input

### Example questions

- *What was the total revenue last year vs the previous year?*
- *How did employee expenses change year-on-year?*
- *What are the total assets and total liabilities?*
- *Summarise the cash flow statement.*
- *What borrowings were taken on and what is the net debt position?*
- *What is the surplus or deficit for the year?*

### Chat tips

- Type your question and press **Enter** to send
- Press **Shift + Enter** for a new line
- Each response shows a **Pages** badge indicating which pages of the document were retrieved
- Ask follow-up questions — the last 8 turns of conversation history are included with every request

---

## API Reference

All routes are served from the same Flask server. The frontend uses relative `/api/...` paths.

| Method   | Endpoint       | Description                                      |
|----------|----------------|--------------------------------------------------|
| `GET`    | `/`            | Renders `templates/index.html`                   |
| `GET`    | `/api/status`  | Returns current index state                      |
| `POST`   | `/api/ingest`  | Upload and index a PDF                           |
| `POST`   | `/api/chat`    | Ask a question — returns an SSE stream           |
| `DELETE` | `/api/reset`   | Wipe the vector store and reset all state        |
| `GET`    | `/api/history` | Return full conversation history as JSON         |

### `POST /api/ingest`

Accepts `multipart/form-data`:

| Field     | Type   | Required | Description                          |
|-----------|--------|----------|--------------------------------------|
| `file`    | File   | ✅       | PDF file to index                    |
| `api_key` | String | ✅       | OpenAI API key                       |
| `base_url`| String | ❌       | Custom OpenAI-compatible base URL    |

**Response:**
```json
{
  "message": "Indexed successfully",
  "doc_name": "statement.pdf",
  "page_count": 7,
  "chunk_count": 24
}
```

### `POST /api/chat`

Accepts `application/json`:

```json
{ "question": "What is the total revenue?" }
```

Returns a **Server-Sent Events (SSE)** stream with three event types:

```
data: {"type": "sources", "pages": [1, 2, 3]}

data: {"type": "token", "text": "The total revenue"}

data: {"type": "done"}
```

### `GET /api/status`

```json
{
  "indexed": true,
  "doc_name": "statement.pdf",
  "page_count": 7,
  "chunk_count": 24
}
```

---

## How It Works

```
PDF Upload
   │
   ▼
pypdf extracts text per page
   │
   ▼
Text split into overlapping chunks
(450 words per chunk, 70-word overlap)
   │
   ▼
OpenAI text-embedding-3-small
generates a vector for each chunk
   │
   ▼
Vectors stored in ChromaDB (cosine similarity index)
   │
   ▼
─────────── Chat Query ───────────
   │
   ▼
Query embedded with text-embedding-3-small
   │
   ▼
Top 6 most similar chunks retrieved from ChromaDB
   │
   ▼
Chunks + last 8 conversation turns sent to gpt-4o-mini
   │
   ▼
Answer streamed back token by token via SSE
```

---

## Configuration

Key constants at the top of `app.py`:

| Constant      | Default                   | Description                              |
|---------------|---------------------------|------------------------------------------|
| `EMBED_MODEL` | `text-embedding-3-small`  | OpenAI embedding model                   |
| `CHAT_MODEL`  | `gpt-4o-mini`             | OpenAI chat model                        |
| `CHUNK_WORDS` | `450`                     | Words per chunk                          |
| `OVERLAP`     | `70`                      | Overlapping words between chunks         |
| `TOP_K`       | `6`                       | Number of chunks retrieved per query     |

---

## Environment Variables

You can optionally store your API key in a `.env` file instead of entering it in the UI each time:

```bash
# .env
OPENAI_API_KEY=sk-...
```

`python-dotenv` will load it automatically when the server starts. The UI field will still override this if filled in.

---

## Notes

- The `uploads/` and `chroma_db/` directories are created automatically on first run
- Re-uploading a PDF resets and rebuilds the collection from scratch
- ChromaDB persists to disk — embeddings survive server restarts without re-indexing
- LLM temperature is set to `0.1` for factual, consistent financial answers
- The app is single-user / single-document by design; for multi-user deployments, replace the in-memory `state` dict with a proper session or database layer
