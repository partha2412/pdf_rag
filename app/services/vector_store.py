import uuid
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import uuid

COLLECTION_NAME = "pdf_documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_DB_PATH = "data/vector_db"

# Initialize model and local persistent Qdrant client once
embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
qdrant_client = QdrantClient(path=VECTOR_DB_PATH)


def _ensure_collection() -> None:
    """Create the Qdrant collection if it does not already exist."""
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        vector_size = embedder.get_embedding_dimension()
        if vector_size is None:
            raise ValueError(f"Could not determine embedding dimension for {EMBEDDING_MODEL_NAME}")
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )



def store_chunks(chunks: List[Dict[str, Any]], source: str) -> int:
    if not chunks:
        return 0

    _ensure_collection()

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=False).tolist()

    points = []

    for chunk, vector in zip(chunks, embeddings):
        point_id = str(uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{source}:{chunk.get('page')}:{chunk['text']}"
        ))

        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "source": source,
                    "page": chunk.get("page"),
                    "text": chunk["text"],
                },
            )
        )

    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    return len(points)



def search_similar_chunks(query: str, top_k: int = 3):
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        return []

    query_vector = embedder.encode(query).tolist()

    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k * 5,
    ).points

    unique = []
    seen = set()

    for hit in results:
        if not hit.payload:
            continue

        text = hit.payload.get("text", "")

        if text in seen:
            continue

        seen.add(text)

        unique.append({
            "source": hit.payload.get("source", "unknown"),
            "page": hit.payload.get("page"),
            "text": text,
            "score": hit.score,
        })

        if len(unique) >= top_k:
            break

    return unique

