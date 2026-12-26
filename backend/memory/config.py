"""Configuration helpers for ChromaDB and local embedding models."""

import os
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_CHROMA_PERSIST_DIRECTORY = "./data/chroma_db"
DEFAULT_CHROMA_COLLECTION_NAME = "agentos_memories"
DEFAULT_LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _load_env() -> None:
    """Load environment variables from .env if present without overriding OS env."""
    load_dotenv(override=False)


def get_chroma_persist_directory() -> str:
    """Return the local filesystem path for ChromaDB persistent storage."""
    _load_env()
    raw_path = os.getenv("CHROMA_PERSIST_DIRECTORY", "").strip()
    path = raw_path or DEFAULT_CHROMA_PERSIST_DIRECTORY
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def get_chroma_collection_name() -> str:
    """Return the ChromaDB collection name used for long-term semantic memory."""
    _load_env()
    name = os.getenv("CHROMA_COLLECTION_NAME", "").strip()
    return name or DEFAULT_CHROMA_COLLECTION_NAME


def get_local_embedding_model() -> str:
    """Return the local SentenceTransformer model name."""
    _load_env()
    model = os.getenv("LOCAL_EMBEDDING_MODEL", "").strip()
    return model or DEFAULT_LOCAL_EMBEDDING_MODEL
