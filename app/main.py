import json
import logging
import os
import uuid
from collections import defaultdict
from datetime import datetime
from typing import Dict, List

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.logging_config import setup_logging
from app.models import (
    UploadResponse,
    AskRequest,
    AskResponse,
    Source,
    DocumentInfo,
    DocumentListResponse,
)
from app.pdf_processor import extract_pages, chunk_pages
from app.vector_store import vector_store
from app.llm_service import llm_service
from app.auth import verify_api_key

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="PDF Question-Answering API",
    description="Upload PDF documents and ask questions answered strictly from their content.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(os.path.dirname(settings.METADATA_DB) or ".", exist_ok=True)

# In-memory conversation history keyed by session_id (bonus requirement).
# For production this would move to Redis/DB; kept simple and explicit here.
CONVERSATION_HISTORY: Dict[str, List[Dict]] = defaultdict(list)
MAX_HISTORY_TURNS = 6


def _load_metadata() -> Dict:
    if os.path.exists(settings.METADATA_DB):
        with open(settings.METADATA_DB, "r") as f:
            return json.load(f)
    return {}


def _save_metadata(meta: Dict) -> None:
    with open(settings.METADATA_DB, "w") as f:
        json.dump(meta, f, indent=2, default=str)


@app.get("/health", tags=["Meta"])
async def health():
    return {"status": "ok", "llm_provider": settings.LLM_PROVIDER}


@app.post("/documents/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...), _: None = Depends(verify_api_key)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds max size of {settings.MAX_FILE_SIZE_MB} MB.",
        )
    if size_mb == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    document_id = str(uuid.uuid4())
    meta = _load_metadata()

    try:
        # Persist original file (useful for audits / re-processing)
        save_path = os.path.join(settings.UPLOAD_DIR, f"{document_id}.pdf")
        with open(save_path, "wb") as f:
            f.write(file_bytes)

        pages = extract_pages(file_bytes)
        if not pages:
            raise ValueError("Could not read any pages from the PDF.")

        chunks = chunk_pages(pages, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
        if not chunks:
            raise ValueError(
                "No extractable text found (even after OCR fallback). "
                "The PDF may be empty, corrupted, or OCR dependencies are missing."
            )

        vector_store.add_chunks(document_id, file.filename, chunks)

        meta[document_id] = {
            "document_id": document_id,
            "filename": file.filename,
            "upload_time": datetime.utcnow().isoformat(),
            "num_pages": len(pages),
            "num_chunks": len(chunks),
            "status": "ready",
        }
        _save_metadata(meta)

        logger.info(f"Uploaded and indexed '{file.filename}' as {document_id} "
                    f"({len(pages)} pages, {len(chunks)} chunks)")

        return UploadResponse(
            document_id=document_id,
            filename=file.filename,
            status="ready",
            message=f"Document processed successfully: {len(pages)} pages, {len(chunks)} chunks indexed.",
        )

    except Exception as e:
        logger.exception(f"Failed to process upload '{file.filename}'")
        meta[document_id] = {
            "document_id": document_id,
            "filename": file.filename,
            "upload_time": datetime.utcnow().isoformat(),
            "num_pages": 0,
            "num_chunks": 0,
            "status": "failed",
        }
        _save_metadata(meta)
        raise HTTPException(status_code=500, detail=f"Failed to process document: {e}")


@app.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
async def list_documents(_: None = Depends(verify_api_key)):
    meta = _load_metadata()
    docs = [DocumentInfo(**d) for d in meta.values()]
    docs.sort(key=lambda d: d.upload_time, reverse=True)
    return DocumentListResponse(documents=docs)


@app.delete("/documents/{document_id}", tags=["Documents"])
async def delete_document(document_id: str, _: None = Depends(verify_api_key)):
    meta = _load_metadata()
    if document_id not in meta:
        raise HTTPException(status_code=404, detail="Document not found.")
    vector_store.delete_document(document_id)
    file_path = os.path.join(settings.UPLOAD_DIR, f"{document_id}.pdf")
    if os.path.exists(file_path):
        os.remove(file_path)
    del meta[document_id]
    _save_metadata(meta)
    return {"message": "Document deleted."}


def _validate_document_id(document_id: str):
    if document_id:
        meta = _load_metadata()
        if document_id not in meta:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")


@app.post("/ask", response_model=AskResponse, tags=["Question Answering"])
async def ask_question(req: AskRequest, _: None = Depends(verify_api_key)):
    _validate_document_id(req.document_id)

    hits = vector_store.query(req.question, top_k=settings.TOP_K, document_id=req.document_id)

    history = None
    if req.session_id:
        history = CONVERSATION_HISTORY[req.session_id][-(MAX_HISTORY_TURNS * 2):]

    try:
        answer = await llm_service.answer(req.question, hits, history)
    except Exception as e:
        logger.exception("LLM call failed")
        raise HTTPException(status_code=502, detail=f"LLM provider error: {e}")

    answerable = "cannot answer" not in answer.lower()
    sources = (
        [
            Source(page=h["page"], document_id=h["document_id"], filename=h["filename"], snippet=h["text"][:200])
            for h in hits
        ]
        if answerable
        else []
    )

    if req.session_id:
        CONVERSATION_HISTORY[req.session_id].append({"role": "user", "content": req.question})
        CONVERSATION_HISTORY[req.session_id].append({"role": "assistant", "content": answer})

    return AskResponse(answer=answer, sources=sources, answerable=answerable)


@app.post("/ask/stream", tags=["Question Answering"])
async def ask_question_stream(req: AskRequest, _: None = Depends(verify_api_key)):
    """Same as /ask but streams the answer token-by-token (bonus requirement)."""
    _validate_document_id(req.document_id)

    hits = vector_store.query(req.question, top_k=settings.TOP_K, document_id=req.document_id)
    history = CONVERSATION_HISTORY[req.session_id][-(MAX_HISTORY_TURNS * 2):] if req.session_id else None

    async def generate():
        full_answer = ""
        try:
            async for token in llm_service.answer_stream(req.question, hits, history):
                full_answer += token
                yield token
        except Exception as e:
            logger.exception("Streaming LLM call failed")
            yield f"\n[error: {e}]"
        if req.session_id and full_answer:
            CONVERSATION_HISTORY[req.session_id].append({"role": "user", "content": req.question})
            CONVERSATION_HISTORY[req.session_id].append({"role": "assistant", "content": full_answer})

    return StreamingResponse(generate(), media_type="text/plain")
