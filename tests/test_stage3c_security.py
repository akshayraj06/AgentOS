"""Offline tests for Phase 10.11.11 Stage 3C security enforcement.

Covers:
- Conversation and message ownership (401 unauthenticated, 404 cross-user/NULL)
- Task-to-conversation ownership (API & service-layer enforcement)
- Supervisor & Research execution route authentication (approval & non-approval)
- ChromaDB tenant isolation (metadata owner_id, mandatory filters, legacy invisibility,
  forged owner_id rejection, no cross-user read/delete)
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from backend.api.agents import get_llm_model
from backend.api.supervisor import get_supervisor_model
from backend.api.tasks import get_supervisor_task_publisher
from backend.database.session import Base, create_db_engine, get_db
from backend.main import app
from backend.memory.context import retrieve_memory_context, save_workflow_memory
from backend.memory.memory_service import (
    MemoryNotFoundError,
    MemoryService,
    get_memory_service,
)
from backend.models.database_models import Conversation, User
from backend.services.auth_service import (
    SESSION_COOKIE_NAME,
    create_user_session,
    hash_password,
)
from backend.services.conversation_service import create_conversation, save_message
from backend.services.task_service import TaskNotFoundError, create_task


class _FakeEmbedder:
    def embed_text(self, text: str) -> list[float]:
        # Simple deterministic 3-dim unit-ish vector
        return [float(len(text) % 7 + 1), 1.0, 0.5]


class _FakeChromaCollection:
    """In-memory stand-in for a ChromaDB collection with strict metadata filtering."""

    def __init__(self) -> None:
        self._rows: dict[str, dict] = {}
        self.last_query_kwargs: dict | None = None

    def count(self) -> int:
        return len(self._rows)

    def add(self, ids, embeddings, documents, metadatas) -> None:
        for i, doc_id in enumerate(ids):
            self._rows[doc_id] = {
                "embedding": embeddings[i],
                "document": documents[i],
                "metadata": dict(metadatas[i] or {}),
            }

    @staticmethod
    def _matches(meta: dict, where: dict | None) -> bool:
        if not where:
            return True
        if "$and" in where:
            return all(_FakeChromaCollection._matches(meta, c) for c in where["$and"])
        for k, v in where.items():
            if meta.get(k) != v:
                return False
        return True

    def get(self, ids=None, where=None, include=None):
        matched_ids, matched_docs, matched_metas = [], [], []
        candidates = ids if ids is not None else list(self._rows.keys())
        for doc_id in candidates:
            row = self._rows.get(doc_id)
            if row is None:
                continue
            if not self._matches(row["metadata"], where):
                continue
            matched_ids.append(doc_id)
            matched_docs.append(row["document"])
            matched_metas.append(dict(row["metadata"]))
        return {"ids": matched_ids, "documents": matched_docs, "metadatas": matched_metas}

    def query(self, query_embeddings, n_results=5, where=None, include=None):
        self.last_query_kwargs = {
            "n_results": n_results,
            "where": where,
            "include": include,
        }
        res = self.get(where=where)
        ids = res["ids"][:n_results]
        docs = res["documents"][:n_results]
        metas = res["metadatas"][:n_results]
        distances = [0.05 for _ in ids]
        return {
            "ids": [ids],
            "documents": [docs],
            "metadatas": [metas],
            "distances": [distances],
        }

    def delete(self, ids) -> None:
        for doc_id in ids:
            self._rows.pop(doc_id, None)


class _FakeChromaClient:
    def __init__(self) -> None:
        self.collection = _FakeChromaCollection()

    def get_or_create_collection(self, name: str, metadata: dict | None = None):
        return self.collection


class TestStage3CConversationMemorySecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_stage3c.db"
        self.engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

        def override_get_db():
            session = self.SessionLocal()
            try:
                yield session
            finally:
                session.close()

        self.chroma_client = _FakeChromaClient()
        self.memory_service = MemoryService(
            client=self.chroma_client,
            collection_name="test_stage3c_collection",
            embedding_provider=_FakeEmbedder(),
        )

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_memory_service] = lambda: self.memory_service
        self._patches = [
            patch("backend.main.init_checkpointer"),
            patch("backend.main.close_checkpointer"),
        ]
        for p in self._patches:
            p.start()

        db = self.SessionLocal()
        try:
            pw_hash = hash_password("Test-Pass!123")
            self.user_a = User(email="alice3c@example.com", password_hash=pw_hash, role="user", is_active=True)
            self.user_b = User(email="bob3c@example.com", password_hash=pw_hash, role="user", is_active=True)
            self.admin = User(email="admin3c@example.com", password_hash=pw_hash, role="admin", is_active=True)
            db.add_all([self.user_a, self.user_b, self.admin])
            db.commit()
            for u in (self.user_a, self.user_b, self.admin):
                db.refresh(u)

            _, self.token_a = create_user_session(db, self.user_a.id)
            _, self.token_b = create_user_session(db, self.user_b.id)
            _, self.token_admin = create_user_session(db, self.admin.id)
        finally:
            db.close()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        app.dependency_overrides.clear()
        self.engine.dispose()
        self._tmpdir.cleanup()

    def _client(self, token: str | None = None) -> TestClient:
        client = TestClient(app)
        if token is not None:
            client.cookies.set(SESSION_COOKIE_NAME, token)
            client.headers.update({"Origin": "http://testserver"})
        return client

    def test_unauthenticated_conversation_memory_and_execution_routes_return_401(self) -> None:
        db = self.SessionLocal()
        try:
            conv = create_conversation(db, "Alice conv", owner_id=self.user_a.id)
            conv_id = conv.id
        finally:
            db.close()

        anon = self._client()
        # Conversations
        self.assertEqual(anon.post("/api/conversations", json={"title": "x"}).status_code, 401)
        self.assertEqual(anon.get("/api/conversations").status_code, 401)
        self.assertEqual(anon.get(f"/api/conversations/{conv_id}").status_code, 401)
        self.assertEqual(anon.get(f"/api/conversations/{conv_id}/messages").status_code, 401)
        self.assertEqual(
            anon.post(
                f"/api/conversations/{conv_id}/messages",
                json={"role": "user", "content": "hi"},
            ).status_code,
            401,
        )
        self.assertEqual(anon.delete(f"/api/conversations/{conv_id}").status_code, 401)
        # Memory
        self.assertEqual(anon.post("/api/memory", json={"content": "secret note"}).status_code, 401)
        self.assertEqual(anon.post("/api/memory/search", json={"query": "secret"}).status_code, 401)
        self.assertEqual(anon.get("/api/memory/mem-1").status_code, 401)
        self.assertEqual(anon.delete("/api/memory/mem-1").status_code, 401)
        # Supervisor (both approval and non-approval) and Research
        self.assertEqual(
            anon.post(
                "/api/agents/supervisor",
                json={"query": "run without approval", "require_approval": False},
            ).status_code,
            401,
        )
        self.assertEqual(
            anon.post(
                "/api/agents/supervisor",
                json={"query": "run with approval", "require_approval": True},
            ).status_code,
            401,
        )
        self.assertEqual(
            anon.post("/api/agents/research", json={"query": "research topic"}).status_code,
            401,
        )

    def test_conversation_and_message_ownership_and_legacy_null_isolation(self) -> None:
        client_a = self._client(self.token_a)
        client_b = self._client(self.token_b)
        client_admin = self._client(self.token_admin)

        # Client-supplied owner_id/user_id ignored
        r_create = client_a.post(
            "/api/conversations",
            json={"title": "Alice private", "owner_id": self.user_b.id, "user_id": self.user_b.id},
        )
        self.assertEqual(r_create.status_code, 201)
        conv_a_id = r_create.json()["id"]

        db = self.SessionLocal()
        try:
            self.assertEqual(db.get(Conversation, conv_a_id).owner_id, self.user_a.id)
            legacy = create_conversation(db, "Legacy NULL conv", owner_id=None)
            save_message(db, legacy.id, "user", "legacy secret")
            legacy_id = legacy.id
        finally:
            db.close()

        # Alice can add/list/read own conversation & messages
        m_add = client_a.post(
            f"/api/conversations/{conv_a_id}/messages",
            json={"role": "user", "content": "Alice message"},
        )
        self.assertEqual(m_add.status_code, 201)
        self.assertEqual(client_a.get(f"/api/conversations/{conv_a_id}").status_code, 200)
        self.assertEqual(len(client_a.get(f"/api/conversations/{conv_a_id}/messages").json()["messages"]), 1)
        self.assertEqual(client_a.get("/api/conversations").json()["total"], 1)

        # Bob and Admin CANNOT access Alice's or NULL-owner conversations/messages
        for c in (client_b, client_admin):
            self.assertEqual(c.get("/api/conversations").json()["total"], 0)
            self.assertEqual(c.get(f"/api/conversations/{conv_a_id}").status_code, 404)
            self.assertEqual(c.get(f"/api/conversations/{conv_a_id}/messages").status_code, 404)
            self.assertEqual(
                c.post(
                    f"/api/conversations/{conv_a_id}/messages",
                    json={"role": "user", "content": "hijack"},
                ).status_code,
                404,
            )
            self.assertEqual(c.delete(f"/api/conversations/{conv_a_id}").status_code, 404)
            self.assertEqual(c.get(f"/api/conversations/{legacy_id}").status_code, 404)
            self.assertEqual(c.get(f"/api/conversations/{legacy_id}/messages").status_code, 404)
            self.assertEqual(c.delete(f"/api/conversations/{legacy_id}").status_code, 404)

        # Alice can delete her own conversation
        self.assertEqual(client_a.delete(f"/api/conversations/{conv_a_id}").status_code, 200)

    def test_task_and_supervisor_validate_conversation_ownership(self) -> None:
        db = self.SessionLocal()
        try:
            conv_a = create_conversation(db, "Alice conv", owner_id=self.user_a.id)
            conv_legacy = create_conversation(db, "Legacy conv", owner_id=None)
            conv_a_id, conv_legacy_id = conv_a.id, conv_legacy.id

            # Service layer blocks foreign and NULL-owner conversation attachments
            with self.assertRaises(TaskNotFoundError):
                create_task(db, user_query="Cross", owner_id=self.user_b.id, conversation_id=conv_a_id)
            with self.assertRaises(TaskNotFoundError):
                create_task(db, user_query="Legacy", owner_id=self.user_a.id, conversation_id=conv_legacy_id)
            with self.assertRaises(TaskNotFoundError):
                create_task(db, user_query="Unowned on owned", owner_id=None, conversation_id=conv_a_id)
        finally:
            db.close()

        app.dependency_overrides[get_supervisor_task_publisher] = lambda: (lambda **_kw: None)
        client_b = self._client(self.token_b)

        # Background task submit rejects foreign & NULL-owner conversations with 404
        self.assertEqual(
            client_b.post(
                "/api/tasks/supervisor",
                json={"query": "Task", "conversation_id": conv_a_id},
            ).status_code,
            404,
        )
        self.assertEqual(
            client_b.post(
                "/api/tasks/supervisor",
                json={"query": "Task", "conversation_id": conv_legacy_id},
            ).status_code,
            404,
        )

        # Synchronous supervisor route rejects foreign & NULL-owner conversations with 404
        app.dependency_overrides[get_supervisor_model] = lambda: MagicMock()
        with patch("backend.api.supervisor.run_supervisor_workflow") as mock_wf:
            self.assertEqual(
                client_b.post(
                    "/api/agents/supervisor",
                    json={"query": "Sync", "conversation_id": conv_a_id, "require_approval": False},
                ).status_code,
                404,
            )
            self.assertEqual(
                client_b.post(
                    "/api/agents/supervisor",
                    json={"query": "Sync", "conversation_id": conv_legacy_id, "require_approval": False},
                ).status_code,
                404,
            )
            mock_wf.assert_not_called()

        # Authenticated research route works
        with patch(
            "backend.api.agents.run_research_agent",
            return_value={
                "user_query": "q",
                "research_result": "ok",
                "status": "completed",
                "sources": [],
            },
        ):
            app.dependency_overrides[get_llm_model] = lambda: MagicMock()
            self.assertEqual(
                client_b.post("/api/agents/research", json={"query": "q"}).status_code,
                200,
            )

    def test_chromadb_tenant_isolation_and_legacy_invisibility(self) -> None:
        # Seed a legacy vector document directly without owner_id metadata
        self.chroma_client.collection.add(
            ids=["legacy-vec-1"],
            embeddings=[[1.0, 1.0, 0.5]],
            documents=["legacy private content without owner"],
            metadatas=[{"conversation_id": "old-conv", "source_type": "manual"}],
        )

        client_a = self._client(self.token_a)
        client_b = self._client(self.token_b)

        # Alice stores memory (spoofed owner_id ignored!)
        add_a = client_a.post(
            "/api/memory",
            json={"content": "Shared identical memory text for tenant test", "owner_id": self.user_b.id},
        )
        self.assertEqual(add_a.status_code, 201)
        mem_a_id = add_a.json()["id"]
        self.assertEqual(add_a.json()["metadata"]["owner_id"], self.user_a.id)

        # Bob stores identical text -> must create separate tenant record, NOT collide with Alice!
        add_b = client_b.post(
            "/api/memory",
            json={"content": "Shared identical memory text for tenant test"},
        )
        self.assertEqual(add_b.status_code, 201)
        mem_b_id = add_b.json()["id"]
        self.assertNotEqual(mem_a_id, mem_b_id)
        self.assertEqual(add_b.json()["metadata"]["owner_id"], self.user_b.id)

        # Search ALWAYS passes mandatory owner_id filter and never returns legacy/foreign docs
        search_a = client_a.post("/api/memory/search", json={"query": "memory text", "top_k": 10})
        self.assertEqual(search_a.status_code, 200)
        self.assertEqual([m["id"] for m in search_a.json()["matches"]], [mem_a_id])
        self.assertEqual(
            self.chroma_client.collection.last_query_kwargs["where"],
            {"owner_id": self.user_a.id},
        )

        # Cross-user and legacy GET / DELETE return 404
        self.assertEqual(client_b.get(f"/api/memory/{mem_a_id}").status_code, 404)
        self.assertEqual(client_b.delete(f"/api/memory/{mem_a_id}").status_code, 404)
        self.assertEqual(client_a.get("/api/memory/legacy-vec-1").status_code, 404)
        self.assertEqual(client_a.delete("/api/memory/legacy-vec-1").status_code, 404)

        # Direct service-layer owner enforcement
        with self.assertRaises(MemoryNotFoundError):
            self.memory_service.get_memory(mem_a_id, owner_id=self.user_b.id, require_owner=True)
        with self.assertRaises(MemoryNotFoundError):
            self.memory_service.delete_memory("legacy-vec-1", owner_id=self.user_a.id, require_owner=True)

        # Context helpers propagate owner_id and filter out missing/foreign owner docs
        saved, _ = save_workflow_memory(
            self.memory_service,
            "Substantive approved workflow memory entry for Alice.",
            conversation_id="conv-x",
            status="completed",
            approved=True,
            owner_id=self.user_a.id,
        )
        self.assertTrue(saved)
        found_a, _, _ = retrieve_memory_context(
            self.memory_service,
            "workflow memory",
            conversation_id="conv-x",
            owner_id=self.user_a.id,
        )
        found_b, _, _ = retrieve_memory_context(
            self.memory_service,
            "workflow memory",
            conversation_id="conv-x",
            owner_id=self.user_b.id,
        )
        self.assertEqual(len(found_a), 1)
        self.assertEqual(len(found_b), 0)

        # Legacy record remains completely untouched in collection
        self.assertIn("legacy-vec-1", self.chroma_client.collection._rows)

    def test_memory_missing_owner_signature_mismatch_and_adapter_error_fail_closed(self) -> None:
        # Missing owner_id with require_owner=True never falls back to unfiltered search
        self.assertEqual(
            self.memory_service.search_memories("anything", owner_id=None, require_owner=True),
            [],
        )
        with self.assertRaises(Exception):
            self.memory_service.add_memory("text", owner_id=None, require_owner=True)

        # Adapter missing owner_id/require_owner kwargs fails closed cleanly
        class _LegacyAdapter:
            def search_memories(self, query: str, top_k: int = 3, conversation_id: str | None = None):
                return [{"id": "leak", "content": "other user", "score": 0.99, "metadata": {}}]

        found, ctx, warn = retrieve_memory_context(
            _LegacyAdapter(),
            "query",
            conversation_id="conv-1",
            owner_id=self.user_a.id,
        )
        self.assertEqual(found, [])
        self.assertEqual(ctx, "")
        self.assertIsNotNone(warn)

        # Unexpected retrieval failure never returns another user's memory
        failing = MagicMock()
        failing.search_memories.side_effect = RuntimeError("storage unavailable")
        found2, ctx2, warn2 = retrieve_memory_context(
            failing,
            "query",
            conversation_id="conv-1",
            owner_id=self.user_a.id,
        )
        self.assertEqual(found2, [])
        self.assertEqual(ctx2, "")
        self.assertIsNotNone(warn2)


if __name__ == "__main__":
    unittest.main()
