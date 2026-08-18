from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    upload_time: datetime
    num_pages: int
    num_chunks: int
    status: str  # "processing" | "ready" | "failed"


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    message: str


class Source(BaseModel):
    page: int
    document_id: str
    filename: str
    snippet: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural language question")
    document_id: Optional[str] = Field(
        None, description="Restrict search to a single document. Omit to search all uploaded documents."
    )
    session_id: Optional[str] = Field(
        None, description="Optional session id to maintain conversation history for follow-up questions."
    )


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]
    answerable: bool


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
