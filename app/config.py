from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App settings
    APP_NAME: str = "PDF RAG API"
    UPLOAD_DIR: str = "data/uploads"

    # PDF Chunking settings
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150

    # Embedding & Vector DB settings
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    VECTOR_DB_PATH: str = "data/vector_db"
    QDRANT_URL: str | None = None  # Set to "http://localhost:6333" if using Docker
    COLLECTION_NAME: str = "pdf_documents"

    # Ollama LLM settings
    OLLAMA_MODEL: str = "llama3.1:8b"
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
