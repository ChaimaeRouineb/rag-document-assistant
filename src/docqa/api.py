"""HTTP API (ASGI, Starlette).

Endpoints
---------
GET  /health              -> status and index size
POST /ask                 -> {"question": "..."} -> answer with citations
POST /documents           -> upload a .md/.txt/.pdf/.docx file (multipart field "file"); re-indexes
GET  /documents           -> list indexed sources and chunk counts

Run:  uvicorn docqa.api:app --app-dir src
Configure with environment variables: DOCQA_DOCS_DIR, DOCQA_RETRIEVER, DOCQA_GENERATOR.
"""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .answer import DocumentAssistant
from .ingest import SUPPORTED_EXTENSIONS, chunk_blocks, load_blocks, load_documents

DEFAULT_DOCS = Path(__file__).resolve().parents[2] / "data" / "sample_docs"
MAX_QUESTION_CHARS = 1000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class State:
    def __init__(self) -> None:
        docs_dir = Path(os.getenv("DOCQA_DOCS_DIR", DEFAULT_DOCS))
        self.retriever = os.getenv("DOCQA_RETRIEVER", "hybrid")
        self.generator = os.getenv("DOCQA_GENERATOR", "extractive")
        self.chunks = load_documents(docs_dir)
        self.rebuild()

    def rebuild(self) -> None:
        self.assistant = DocumentAssistant(self.chunks, self.retriever, self.generator)


state = State()


async def health(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "chunks": len(state.chunks), "retriever": state.retriever})


async def ask(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except ValueError:
        return JSONResponse({"error": "Body must be JSON."}, status_code=400)
    question = str(payload.get("question", "")).strip() if isinstance(payload, dict) else ""
    if not question:
        return JSONResponse({"error": "Field 'question' is required."}, status_code=422)
    if len(question) > MAX_QUESTION_CHARS:
        return JSONResponse({"error": "Question is too long."}, status_code=422)
    return JSONResponse(state.assistant.ask(question).to_dict())


async def list_documents(_: Request) -> JSONResponse:
    counts = Counter(c.source for c in state.chunks)
    return JSONResponse({"documents": [{"source": s, "chunks": n} for s, n in sorted(counts.items())]})


async def upload_document(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "filename"):
        return JSONResponse({"error": "Multipart field 'file' is required."}, status_code=422)
    name = Path(upload.filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return JSONResponse({"error": f"Unsupported file type '{suffix}'."}, status_code=415)
    data = await upload.read()
    if len(data) > MAX_UPLOAD_BYTES:
        return JSONResponse({"error": "File larger than 10 MB."}, status_code=413)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(data)
        try:
            new_chunks = chunk_blocks(name, load_blocks(path))
        except Exception as error:  # noqa: BLE001 - report parsing problems to the client
            return JSONResponse({"error": f"Could not read file: {error}"}, status_code=400)
    if not new_chunks:
        return JSONResponse({"error": "No text found in file."}, status_code=400)
    state.chunks = [c for c in state.chunks if c.source != name] + new_chunks
    state.rebuild()
    return JSONResponse({"source": name, "chunks": len(new_chunks)}, status_code=201)


app = Starlette(
    routes=[
        Route("/health", health),
        Route("/ask", ask, methods=["POST"]),
        Route("/documents", list_documents, methods=["GET"]),
        Route("/documents", upload_document, methods=["POST"]),
    ]
)
