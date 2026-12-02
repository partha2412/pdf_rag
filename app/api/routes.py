import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas import QueryRequest, QueryResponse, UploadResponse
from app.services.pdf_processor import process_pdf
from app.services.pdf_to_text import extract_pdf_to_string
from app.services.vector_store import store_chunks
from app.services.rag_engine import generate_answer
from app.services.chunk_text import create_chunks

router = APIRouter(tags=["RAG"])

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):
    """Upload a PDF, extract and chunk text, and store embeddings."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_path = UPLOAD_DIR / file.filename

    try:
        # Save uploaded PDF locally
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Extract text
        text = extract_pdf_to_string(str(file_path))
        # print(text)
        # split into chunks
        chunks = create_chunks(text=text, source=file.filename, overlap=0)
        #store in vector DB
        chunks_stored = store_chunks(chunks, source=file.filename)
        
        # return {"text":text, "chunk": chunks, "db": chunks_stored}
        return UploadResponse(
            filename=file.filename,
            chunks_added=chunks_stored,
            message="PDF ingested successfully.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")
    finally:
        await file.close()


@router.post("/ask", response_model=QueryResponse)
async def ask_question(query: str, top_k: int=5):
    """Query the ingested PDF documents and generate an answer."""
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        answer, sources = generate_answer(
            query,
            top_k,
        )
        result = QueryResponse(
            query=query,
            answer=answer,
            sources=sources,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

