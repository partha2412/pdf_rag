from typing import List, Tuple
import ollama
from app.schemas import SourceChunk
from app.services.vector_db import search_pdf_chunks

OLLAMA_MODEL = "llama3.1:8b"


def generate_answer(query: str, top_k: int = 5) -> Tuple[str, List[SourceChunk]]:
    """Retrieve relevant PDF context and generate a grounded response via Ollama."""
    search_res = search_pdf_chunks(query=query, top_k=top_k)
    retrieved = search_res.get("results", [])

    if not retrieved:
        return (
            "I couldn't find any relevant information in the uploaded PDFs to answer your question.",
            [],
        )

    # Use the pre-formatted context string directly from search_pdf_chunks
    context_text = search_res["context"]
    # print(context_text)
    system_prompt = (
    "You are a precise PDF question-answering assistant. Follow these rules strictly:\n"
    "Use ONLY the facts provided in the Context below. Do not use outside knowledge, assume, or extrapolate.\n"
    "Combine facts across multiple chunks or documents when needed, and ignore irrelevant chunks.\n"
    "State the answer directly and concisely. Never use meta-phrases like 'According to the context', "
    "'Based on the provided document', or 'The text mentions'.\n"
    "If different source documents give conflicting information, clearly distinguish what each source states."
    )


    user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}"

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={
            "temperature": 0.1,
            'num_ctx': 2048,
            'num_predict': -2,
        },
    )

    answer = response["message"]["content"]

    # Map search_pdf_chunks keys (file_name, content) to SourceChunk fields (source, text)
    sources = [
        SourceChunk(
            source=item["file_name"],
            page=item.get("page"),
            text=item["content"],
            score=item.get("score"),
        )
        for item in retrieved
    ]

    return answer, sources
