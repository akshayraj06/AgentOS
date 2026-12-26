"""Long-term semantic memory service backed by ChromaDB."""

from datetime import datetime, timezone
import hashlib
from typing import Any
import uuid

import chromadb

from backend.memory.config import (
    get_chroma_collection_name,
    get_chroma_persist_directory,
)
from backend.memory.embeddings import (
    EmbeddingProvider,
    LocalSentenceTransformerProvider,
)


class InvalidMemoryContentError(ValueError):
    """Raised when memory content or search query is empty or invalid."""


class MemoryNotFoundError(LookupError):
    """Raised when a requested memory ID does not exist."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _content_hash(text: str) -> str:
    normalized = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class MemoryService:
    """Modular ChromaDB memory manager with injectable client and embedder."""

    def __init__(
        self,
        client: Any | None = None,
        collection_name: str | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        self._client = client
        self._collection_name = collection_name or get_chroma_collection_name()
        self._embedding_provider = embedding_provider
        self._collection: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            persist_dir = get_chroma_persist_directory()
            self._client = chromadb.PersistentClient(path=persist_dir)
        return self._client

    def _get_collection(self) -> Any:
        if self._collection is None:
            self._collection = self._get_client().get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def _get_embedder(self) -> EmbeddingProvider:
        if self._embedding_provider is None:
            self._embedding_provider = LocalSentenceTransformerProvider()
        return self._embedding_provider

    def add_memory(
        self,
        content: str,
        conversation_id: str | None = None,
        source_type: str = "manual",
        memory_id: str | None = None,
        *,
        owner_id: str | None = None,
        require_owner: bool = False,
    ) -> dict[str, Any]:
        """Embed and store a semantic memory, avoiding unnecessary duplicates.

        When `require_owner=True`, an authenticated `owner_id` is mandatory and
        always stored in document metadata. Deduplication is scoped by `owner_id`
        so separate tenants never collide or leak existing records.
        """
        cleaned = (content or "").strip()
        if not cleaned:
            raise InvalidMemoryContentError("Memory content cannot be empty.")

        owner_str = (owner_id or "").strip() or None
        if require_owner and not owner_str:
            raise InvalidMemoryContentError("Authenticated owner_id is required.")

        collection = self._get_collection()
        digest = _content_hash(cleaned)
        conv_id = (conversation_id or "").strip()
        source = (source_type or "manual").strip() or "manual"

        # Deduplicate by content hash scoped to owner_id and conversation_id.
        clauses: list[dict[str, Any]] = [{"content_hash": digest}]
        if owner_str is not None:
            clauses.append({"owner_id": owner_str})
        if conv_id:
            clauses.append({"conversation_id": conv_id})
        where_filter: dict[str, Any] = (
            clauses[0] if len(clauses) == 1 else {"$and": clauses}
        )
        existing = collection.get(where=where_filter, include=["documents", "metadatas"])
        existing_ids = existing.get("ids") or []
        if existing_ids:
            existing_id = existing_ids[0]
            existing_doc = (existing.get("documents") or [cleaned])[0]
            existing_meta = (existing.get("metadatas") or [{}])[0] or {}
            if owner_str is None or str(existing_meta.get("owner_id") or "").strip() == owner_str:
                return {
                    "id": existing_id,
                    "content": existing_doc,
                    "metadata": existing_meta,
                    "created": False,
                }

        new_id = (memory_id or str(uuid.uuid4())).strip()
        embedding = self._get_embedder().embed_text(cleaned)
        metadata: dict[str, Any] = {
            "conversation_id": conv_id,
            "source_type": source,
            "created_at": _utc_now_iso(),
            "content_hash": digest,
        }
        if owner_str is not None:
            metadata["owner_id"] = owner_str

        collection.add(
            ids=[new_id],
            embeddings=[embedding],
            documents=[cleaned],
            metadatas=[metadata],
        )
        return {
            "id": new_id,
            "content": cleaned,
            "metadata": metadata,
            "created": True,
        }

    def get_memory(
        self,
        memory_id: str,
        *,
        owner_id: str | None = None,
        require_owner: bool = False,
    ) -> dict[str, Any]:
        """Retrieve a single memory record by ID with optional tenant enforcement.

        When `owner_id` or `require_owner=True` is set, legacy documents missing
        `owner_id` metadata and cross-user documents raise MemoryNotFoundError.
        """
        cleaned_id = (memory_id or "").strip()
        if not cleaned_id:
            raise MemoryNotFoundError("Memory ID cannot be empty.")

        owner_str = (owner_id or "").strip() or None
        if require_owner and not owner_str:
            raise MemoryNotFoundError(f"Memory '{cleaned_id}' was not found.")

        collection = self._get_collection()
        result = collection.get(ids=[cleaned_id], include=["documents", "metadatas"])
        ids = result.get("ids") or []
        if not ids:
            raise MemoryNotFoundError(f"Memory '{cleaned_id}' was not found.")

        meta = (result.get("metadatas") or [{}])[0] or {}
        if owner_str is not None:
            doc_owner = str(meta.get("owner_id") or "").strip()
            if not doc_owner or doc_owner != owner_str:
                raise MemoryNotFoundError(f"Memory '{cleaned_id}' was not found.")

        return {
            "id": ids[0],
            "content": (result.get("documents") or [""])[0],
            "metadata": meta,
        }

    def search_memories(
        self,
        query: str,
        top_k: int = 5,
        conversation_id: str | None = None,
        *,
        owner_id: str | None = None,
        require_owner: bool = False,
    ) -> list[dict[str, Any]]:
        """Run semantic similarity search across stored memories.

        When `require_owner=True`, missing `owner_id` returns `[]` immediately
        without executing any query. When `owner_id` is supplied, every query
        enforces a mandatory `owner_id` ChromaDB metadata filter plus a
        defensive post-filter so legacy/foreign vectors are never returned.
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise InvalidMemoryContentError("Search query cannot be empty.")

        owner_str = (owner_id or "").strip() or None
        if require_owner and not owner_str:
            return []

        collection = self._get_collection()
        total_count = collection.count()
        if total_count == 0:
            return []

        limit = max(1, min(int(top_k), total_count, 50))
        query_embedding = self._get_embedder().embed_text(cleaned_query)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": limit,
            "include": ["documents", "metadatas", "distances"],
        }
        clauses: list[dict[str, Any]] = []
        if owner_str is not None:
            clauses.append({"owner_id": owner_str})
        if conversation_id and conversation_id.strip():
            clauses.append({"conversation_id": conversation_id.strip()})
        if clauses:
            query_kwargs["where"] = (
                clauses[0] if len(clauses) == 1 else {"$and": clauses}
            )

        raw = collection.query(**query_kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        matches: list[dict[str, Any]] = []
        for idx, mem_id in enumerate(ids):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            if owner_str is not None:
                doc_owner = str(meta.get("owner_id") or "").strip()
                if not doc_owner or doc_owner != owner_str:
                    continue
            distance = float(distances[idx]) if idx < len(distances) else 0.0
            similarity = max(0.0, 1.0 - distance)
            matches.append(
                {
                    "id": mem_id,
                    "content": docs[idx] if idx < len(docs) else "",
                    "metadata": meta,
                    "score": round(similarity, 6),
                }
            )
        return matches

    def delete_memory(
        self,
        memory_id: str,
        *,
        owner_id: str | None = None,
        require_owner: bool = False,
    ) -> bool:
        """Delete a memory by ID, enforcing ownership when specified."""
        record = self.get_memory(
            memory_id,
            owner_id=owner_id,
            require_owner=require_owner,
        )
        self._get_collection().delete(ids=[record["id"]])
        return True


_default_memory_service: MemoryService | None = None


def get_memory_service() -> MemoryService:
    """FastAPI dependency returning the shared MemoryService instance."""
    global _default_memory_service
    if _default_memory_service is None:
        _default_memory_service = MemoryService()
    return _default_memory_service
