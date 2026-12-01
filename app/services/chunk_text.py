from typing import Any, Dict, List

def create_chunks(
    text: str, source: str, chunk_size: int = 500, overlap: int = 50
) -> List[Dict[str, Any]]:
    """
    Splits a plain text string into overlapping chunks.
    Returns `chunks` formatted as List[Dict[str, Any]].
    """
    chunks: List[Dict[str, Any]] = []
    text = text.strip()

    if not text:
        return chunks

    start = 0
    chunk_id = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(
                {
                    "id": f"{source}_chunk_{chunk_id}",
                    "text": chunk_text,
                    "metadata": {
                        "source": source,
                        "chunk_index": chunk_id,
                    },
                }
            )
            chunk_id += 1

        # Advance window with overlap
        start += chunk_size - overlap

    return chunks



