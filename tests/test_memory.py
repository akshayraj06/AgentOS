"""Offline unit and API tests for ChromaDB semantic memory.

Uses chromadb.EphemeralClient and DeterministicFakeEmbeddingProvider so no
models are downloaded and no paid API calls are made.
"""

import unittest
import uuid

import chromadb
from fastapi.testclient import TestClient

from backend.main import app
from backend.memory.embeddings import DeterministicFakeEmbeddingProvider
from backend.memory.memory_service import (
    InvalidMemoryContentError,
    MemoryNotFoundError,
    MemoryService,
    get_memory_service,
)


def _create_ephemeral_memory_service() -> MemoryService:
    """Create an isolated in-memory ChromaDB MemoryService for a single test."""
    client = chromadb.EphemeralClient()
    collection_name = f"test_memories_{uuid.uuid4().hex}"
    return MemoryService(
        client=client,
        collection_name=collection_name,
        embedding_provider=DeterministicFakeEmbeddingProvider(dimension=32),
    )


class TestEmbeddingProvider(unittest.TestCase):
    """Verify deterministic fake embeddings behave consistently offline."""

    def test_deterministic_vectors_and_empty_validation(self) -> None:
        embedder = DeterministicFakeEmbeddingProvider(dimension=16)
        v1 = embedder.embed_text("AgentOS uses PostgreSQL")
        v2 = embedder.embed_text("AgentOS uses PostgreSQL")

        self.assertEqual(len(v1), 16)
        self.assertEqual(v1, v2)

        with self.assertRaises(ValueError):
            embedder.embed_text("   ")


class TestMemoryService(unittest.TestCase):
    """Verify MemoryService CRUD, deduplication, and semantic search."""

    def setUp(self) -> None:
        self.service = _create_ephemeral_memory_service()

    def test_add_get_and_deduplicate_memory(self) -> None:
        first = self.service.add_memory(
            content="PostgreSQL stores persistent AgentOS conversations.",
            conversation_id="conv-1",
            source_type="conversation",
        )
        self.assertTrue(first["created"])
        self.assertEqual(first["metadata"]["conversation_id"], "conv-1")
        self.assertEqual(first["metadata"]["source_type"], "conversation")
        self.assertIn("created_at", first["metadata"])

        fetched = self.service.get_memory(first["id"])
        self.assertEqual(fetched["id"], first["id"])
        self.assertEqual(fetched["content"], first["content"])

        duplicate = self.service.add_memory(
            content="  PostgreSQL stores persistent AgentOS conversations. ",
            conversation_id="conv-1",
            source_type="conversation",
        )
        self.assertFalse(duplicate["created"])
        self.assertEqual(duplicate["id"], first["id"])

    def test_search_memories_and_conversation_filter(self) -> None:
        self.assertEqual(self.service.search_memories("anything"), [])

        self.service.add_memory(
            content="Python FastAPI powers the AgentOS backend API.",
            conversation_id="conv-a",
            source_type="manual",
        )
        self.service.add_memory(
            content="Healthcare AI agents assist with clinical triage.",
            conversation_id="conv-b",
            source_type="research",
        )

        results = self.service.search_memories("FastAPI backend API", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertIn("FastAPI", results[0]["content"])

        filtered = self.service.search_memories(
            "FastAPI", top_k=5, conversation_id="conv-b"
        )
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["metadata"]["conversation_id"], "conv-b")

    def test_delete_memory_and_missing_errors(self) -> None:
        created = self.service.add_memory("Temporary semantic memory.")
        self.assertTrue(self.service.delete_memory(created["id"]))

        with self.assertRaises(MemoryNotFoundError):
            self.service.get_memory(created["id"])

        with self.assertRaises(MemoryNotFoundError):
            self.service.delete_memory("non-existent-id")

    def test_empty_content_and_query_rejected(self) -> None:
        with self.assertRaises(InvalidMemoryContentError):
            self.service.add_memory("   ")

        with self.assertRaises(InvalidMemoryContentError):
            self.service.search_memories("   ")


class TestMemoryEndpoints(unittest.TestCase):
    """Verify /api/memory FastAPI endpoints using isolated EphemeralClient."""

    def setUp(self) -> None:
        from unittest.mock import MagicMock
        from backend.api.auth import get_current_user

        self.service = _create_ephemeral_memory_service()
        self.user = MagicMock(
            id="00000000-0000-0000-0000-0000000000a1",
            role="user",
            is_active=True,
        )
        app.dependency_overrides[get_memory_service] = lambda: self.service
        app.dependency_overrides[get_current_user] = lambda: self.user
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_memory_api_lifecycle(self) -> None:
        # 1. Add memory
        create_res = self.client.post(
            "/api/memory",
            json={
                "content": "LangGraph orchestrates multi-agent workflows.",
                "source_type": "research",
            },
        )
        self.assertEqual(create_res.status_code, 201)
        mem = create_res.json()
        mem_id = mem["id"]
        self.assertTrue(mem["created"])

        # 2. Get memory
        get_res = self.client.get(f"/api/memory/{mem_id}")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(get_res.json()["content"], mem["content"])

        # 3. Search memory
        search_res = self.client.post(
            "/api/memory/search",
            json={"query": "LangGraph workflows", "top_k": 3},
        )
        self.assertEqual(search_res.status_code, 200)
        matches = search_res.json()["matches"]
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["id"], mem_id)

        # 4. Delete memory
        del_res = self.client.delete(f"/api/memory/{mem_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(del_res.json()["status"], "deleted")

        # 5. Missing memory returns 404
        missing_res = self.client.get(f"/api/memory/{mem_id}")
        self.assertEqual(missing_res.status_code, 404)

    def test_memory_api_rejects_empty_inputs(self) -> None:
        bad_add = self.client.post("/api/memory", json={"content": "   "})
        self.assertEqual(bad_add.status_code, 422)

        bad_search = self.client.post("/api/memory/search", json={"query": "   "})
        self.assertEqual(bad_search.status_code, 422)


if __name__ == "__main__":
    unittest.main()
