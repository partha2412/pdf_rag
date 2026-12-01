from typing import Tuple, List
import ollama
from app.schemas import SourceChunk
from app.services.vector_store import search_similar_chunks

OLLAMA_MODEL = "llama3.1:8b"


def generate_answer(query: str, top_k: int = 5) -> Tuple[str, List[SourceChunk]]:
    """Retrieve relevant PDF context and generate a grounded response via Ollama."""
    retrieved = search_similar_chunks(query=query, top_k=top_k)

    if not retrieved:
        return (
            "I couldn't find any relevant information in the uploaded PDFs to answer your question.",
            [],
        )

    context_blocks = [
        f"[Source: {item['source']}, Page {item['page']}]\n{item['text']}"
        for item in retrieved
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    
    system_prompt = (
        "You are a precise PDF question-answering assistant. "
        "Answer the user's question using only the information provided in the PDF context. Don't mention According to the provided context...etc "
        "Combine relevant information from multiple context chunks when necessary. "
        "Provide direct, clear, and concise answers without mentioning phrases like "
        "'according to the context' or 'based on the provided document'. "
        "If the answer cannot be found in the provided context, explicitly state "
        "'I don't have enough information to answer this question.' "
        "Never assume, hallucinate, or introduce external information. "
        "Ignore irrelevant context and include only information relevant to the question."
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
        },
    )

    answer = response["message"]["content"]
    sources = [SourceChunk(**item) for item in retrieved]

    return answer, sources
