"""
FinDoc AI — Flask app
======================
Run:  python app.py
Open: http://localhost:5000

Project layout:
  app.py
  templates/
    index.html      ← full frontend UI
  uploads/          ← uploaded PDFs (auto-created)
  chroma_db/        ← vector store (auto-created)

Routes:
  GET    /            → renders templates/index.html
  POST   /api/ingest  → upload & index a PDF
  GET    /api/status  → index status
  POST   /api/chat    → SSE-streamed chat answer
  DELETE /api/reset   → wipe the vector store
  GET    /api/history → full conversation history
"""

import os, re, json
from pathlib import Path
from flask import Flask, request, jsonify, Response, stream_with_context, render_template
from werkzeug.utils import secure_filename

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI
import chromadb
from pypdf import PdfReader

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__)           # Flask automatically looks for templates/ next to app.py

UPLOAD_DIR  = Path("uploads");  UPLOAD_DIR.mkdir(exist_ok=True)
DB_PATH     = "./chroma_db"
COLLECTION  = "financial_docs"
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL  = "gpt-4o-mini"
CHUNK_WORDS = 450
OVERLAP     = 70
TOP_K       = 6

state = {
    "indexed":     False,
    "doc_name":    None,
    "chunk_count": 0,
    "page_count":  0,
    "history":     [],   # [{role, content}]
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def make_openai(api_key, base_url=None):
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)

def extract_pages(pdf_path):
    reader = PdfReader(pdf_path)
    pages  = []
    for i, page in enumerate(reader.pages, 1):
        text = re.sub(r"\n{3,}", "\n\n", (page.extract_text() or "").strip())
        if text:
            pages.append({"page": i, "text": text})
    return pages

def make_chunks(pages):
    chunks, cid = [], 0
    for p in pages:
        words = p["text"].split()
        start = 0
        while start < len(words):
            end = min(start + CHUNK_WORDS, len(words))
            chunks.append({
                "id":   f"c{cid}",
                "text": " ".join(words[start:end]),
                "page": p["page"],
                "idx":  cid,
            })
            cid += 1
            if end == len(words): break
            start += CHUNK_WORDS - OVERLAP
    return chunks

def embed(client, texts):
    out, BATCH = [], 512
    for i in range(0, len(texts), BATCH):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i+BATCH])
        out.extend([x.embedding for x in resp.data])
    return out

def get_collection(reset=False):
    cc = chromadb.PersistentClient(path=DB_PATH)
    if reset:
        try:
            cc.delete_collection(COLLECTION)
        except Exception:
            pass
    return cc.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

def retrieve(query, col, client):
    q_emb = client.embeddings.create(model=EMBED_MODEL, input=[query]).data[0].embedding
    res   = col.query(
        query_embeddings=[q_emb], n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"text": d, "page": m.get("page", "?"), "dist": round(s, 4)}
        for d, m, s in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]

SYSTEM_PROMPT = (
    "You are a precise financial analyst assistant.\n"
    "Answer ONLY from the context provided. Quote exact figures.\n"
    "When comparing years use 'Last Year' and 'Previous Year' labels.\n"
    "Use markdown tables for comparisons. If the context lacks the answer, say so."
)

# ── Frontend ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")   # → templates/index.html

# ── API: status ───────────────────────────────────────────────────────────────
@app.route("/api/status")
def api_status():
    return jsonify({k: state[k] for k in ("indexed", "doc_name", "chunk_count", "page_count")})

# ── API: ingest ───────────────────────────────────────────────────────────────
@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    api_key  = request.form.get("api_key",  "").strip()
    base_url = request.form.get("base_url", "").strip() or None
    file     = request.files.get("file")

    if not api_key:
        return jsonify({"error": "api_key is required"}), 400
    if not file or not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "A PDF file is required"}), 400

    fname    = secure_filename(file.filename)
    pdf_path = UPLOAD_DIR / fname
    file.save(str(pdf_path))

    try:
        client = make_openai(api_key, base_url)
        pages  = extract_pages(str(pdf_path))

        if not pages:
            return jsonify({"error": "Could not extract text from PDF"}), 422

        chunks = make_chunks(pages)
        embs   = embed(client, [c["text"] for c in chunks])

        col = get_collection(reset=True)
        col.upsert(
            ids       = [c["id"]   for c in chunks],
            embeddings= embs,
            documents = [c["text"] for c in chunks],
            metadatas = [{"page": c["page"], "idx": c["idx"]} for c in chunks],
        )

        app.config["OAI_KEY"] = api_key
        app.config["OAI_URL"] = base_url

        state.update({
            "indexed":     True,
            "doc_name":    fname,
            "chunk_count": len(chunks),
            "page_count":  len(pages),
            "history":     [],
        })

        return jsonify({
            "message":     "Indexed successfully",
            "doc_name":    fname,
            "chunk_count": len(chunks),
            "page_count":  len(pages),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API: chat (SSE stream) ────────────────────────────────────────────────────
@app.route("/api/chat", methods=["POST"])
def api_chat():
    data     = request.get_json(force=True)
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify({"error": "question is required"}), 400
    if not state["indexed"]:
        return jsonify({"error": "No document indexed yet"}), 400

    api_key  = app.config.get("OAI_KEY") or data.get("api_key", "")
    base_url = app.config.get("OAI_URL") or data.get("base_url") or None

    try:
        client = make_openai(api_key, base_url)
        col    = get_collection()
        chunks = retrieve(question, col, client)

        ctx  = "\n\n---\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in chunks)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        msgs.extend(state["history"][-8:])
        msgs.append({"role": "user", "content": f"Document context:\n{ctx}\n\nQuestion: {question}"})

        def generate():
            full = ""
            pages_used = sorted({c["page"] for c in chunks})
            yield f"data: {json.dumps({'type': 'sources', 'pages': pages_used})}\n\n"

            stream = client.chat.completions.create(
                model=CHAT_MODEL, messages=msgs,
                temperature=0.1, max_tokens=1024, stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    full += delta
                    yield f"data: {json.dumps({'type': 'token', 'text': delta})}\n\n"

            state["history"].append({"role": "user",      "content": question})
            state["history"].append({"role": "assistant", "content": full})
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return Response(
            stream_with_context(generate()),
            mimetype="text/event-stream",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API: reset ────────────────────────────────────────────────────────────────
@app.route("/api/reset", methods=["DELETE"])
def api_reset():
    get_collection(reset=True)
    state.update({"indexed": False, "doc_name": None,
                  "chunk_count": 0, "page_count": 0, "history": []})
    app.config.pop("OAI_KEY", None)
    app.config.pop("OAI_URL", None)
    return jsonify({"message": "Cleared"})

# ── API: history ──────────────────────────────────────────────────────────────
@app.route("/api/history")
def api_history():
    return jsonify(state["history"])

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  FinDoc AI →  http://localhost:5000\n")
    app.run(debug=True, port=5000, threaded=True)
