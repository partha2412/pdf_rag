from typing import List, Optional
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    filename: str
    chunks_added: int
    message: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The question to ask about the ingested PDFs.")
    top_k: int = Field(default=3, ge=1, le=20, description="Number of relevant chunks to retrieve.")


class SourceChunk(BaseModel):
    source: str
    page: Optional[int] = None
    text: str
    score: Optional[float] = None


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[SourceChunk]
