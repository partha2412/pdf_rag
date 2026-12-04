import os
import uuid
from typing import Any, Dict, List
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

# Load environment variables from .env
load_dotenv()

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "pdf_documents")
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Load embedding model once at module level for fast execution
_embedding_model = SentenceTransformer(MODEL_NAME)


def _get_client() -> QdrantClient:
    """Internal helper to connect to Qdrant Local or Cloud using .env variables."""
    use_cloud = os.getenv("USE_QDRANT_CLOUD", "false").lower() == "true"

    if use_cloud:
        url = os.getenv("QDRANT_CLOUD_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        if not url or not api_key:
            raise ValueError("Missing QDRANT_CLOUD_URL or QDRANT_API_KEY in .env")
        return QdrantClient(url=url, api_key=api_key)

    local_path = os.getenv("QDRANT_LOCAL_PATH", "./qdrant_local_db")
    return QdrantClient(path=local_path)


def store_pdf_chunks(chunks: List[Dict[str, Any]], file_name: str) -> Dict[str, Any]:
    """
    Embeds and stores PDF chunks in Qdrant if the file_name does not already exist.
    Returns a status dictionary.
    """
    if not chunks:
        return {"status": "skipped", "file_name": file_name, "reason": "No chunks provided."}

    client = _get_client()
    vector_size = _embedding_model.get_embedding_dimension()
    if vector_size is None:
        raise ValueError(f"Could not determine embedding dimension for model '{MODEL_NAME}'.")

    # 1. Create collection and payload index if it does not exist
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        # Indexing file_name ensures fast duplicate checks & filtering on Qdrant Cloud
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="file_name",
            field_schema=PayloadSchemaType.KEYWORD,
        )

    # 2. Check for duplicate PDF by file_name
    existing_count = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=Filter(
            must=[FieldCondition(key="file_name", match=MatchValue(value=file_name))]
        ),
        exact=True,
    ).count

    if existing_count > 0:
        return {
            "status": "duplicate",
            "file_name": file_name,
            "stored_chunks": 0,
            "message": f"'{file_name}' already exists in the database ({existing_count} chunks).",
        }

    # 3. Generate embeddings for chunk content
    texts = [chunk["content"] for chunk in chunks]
    embeddings = _embedding_model.encode(texts, show_progress_bar=False).tolist()

    # 4. Prepare points with deterministic UUIDs scoped to file_name + chunk_id
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{file_name}_{chunk['chunk_id']}")),
            vector=vector,
            payload={
                "file_name": file_name,
                "chunk_id": chunk["chunk_id"],
                "page": chunk.get("page"),
                "part": chunk.get("part"),
                "content": chunk["content"],
            },
        )
        for chunk, vector in zip(chunks, embeddings)
    ]

    # 5. Store in Qdrant
    client.upsert(collection_name=COLLECTION_NAME, points=points)

    return {
        "status": "success",
        "file_name": file_name,
        "stored_chunks": len(points),
        "message": f"Successfully embedded and stored {len(points)} chunks.",
    }


def search_pdf_chunks(
    query: str,
    file_name: str | None = None,
    page: int | None = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    Searches stored chunks by semantic similarity, with optional filtering by file_name and page.
    Returns a status dictionary containing matched results.
    """
    client = _get_client()

    if not client.collection_exists(COLLECTION_NAME):
        return {
            "status": "empty",
            "results": [],
            "message": "Collection does not exist yet. Store a PDF first.",
        }

    # Build optional filters
    conditions = []
    if file_name:
        conditions.append(FieldCondition(key="file_name", match=MatchValue(value=file_name)))
    if page is not None:
        conditions.append(FieldCondition(key="page", match=MatchValue(value=page)))

    query_filter = Filter(must=conditions) if conditions else None

    # Embed query and search
    query_vector = _embedding_model.encode(query).tolist()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    )

    matches = []
    for hit in response.points:
        payload = hit.payload or {}
        matches.append(
            {
                "score": round(hit.score, 4),
                "file_name": payload.get("file_name"),
                "chunk_id": payload.get("chunk_id"),
                "page": payload.get("page"),
                "part": payload.get("part"),
                "content": payload.get("content"),
            }
        )


    return {
        "status": "success" if matches else "no_matches",
        "count": len(matches),
        "results": matches,
    }
