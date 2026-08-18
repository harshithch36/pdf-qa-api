"""
Centralized configuration, loaded from environment variables (.env supported).
Keeping all tunables here makes the app 12-factor friendly and easy to
reconfigure per environment (local / docker / cloud) without touching code.
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # --- LLM provider ---
    # "groq"  -> free hosted API, needs GROQ_API_KEY (https://console.groq.com)
    # "ollama"-> fully local, no API key at all, needs Ollama running on the host
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")

    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")

    # --- Embeddings (always local / free, no API key needed) ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # --- Vector store ---
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "documents")

    # --- Chunking ---
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    TOP_K: int = int(os.getenv("TOP_K", "5"))

    # --- Storage ---
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "./data/uploads")
    METADATA_DB: str = os.getenv("METADATA_DB", "./data/metadata.json")

    # --- Auth (simple API key gate, bonus requirement) ---
    API_KEY: str = os.getenv("API_KEY", "")  # empty string disables auth

    # --- Misc ---
    MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "25"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
