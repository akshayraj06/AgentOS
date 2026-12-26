"""Offline tests for Phase 10.11.9 Stage 3A additive ownership schema."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

from sqlalchemy import inspect

from backend.database.session import Base, create_db_engine
from backend.models.database_models import AgentTask, ApprovalRequest, Conversation

_MIGRATION_PATH = (
    Path(__file__).resolve().parent.parent
    / "alembic"
    / "versions"
    / "0006_add_owner_id_columns.py"
)


def _load_migration_module():
    spec = importlib.util.spec_from_file_location(
        "migration_0006_add_owner_id_columns", _MIGRATION_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestOwnershipSchema(unittest.TestCase):
    def test_models_have_nullable_indexed_owner_id_fk_set_null(self) -> None:
        for model in (Conversation, AgentTask, ApprovalRequest):
            col = model.__table__.c["owner_id"]
            self.assertTrue(col.nullable)
            self.assertTrue(col.index)
            self.assertEqual(col.type.length, 36)
            fks = list(col.foreign_keys)
            self.assertEqual(len(fks), 1)
            self.assertEqual(fks[0].target_fullname, "users.id")
            self.assertEqual((fks[0].ondelete or "").upper(), "SET NULL")

        # Existing nullable conversation_id on AgentTask remains unchanged.
        self.assertTrue(AgentTask.__table__.c["conversation_id"].nullable)

    def test_sqlite_schema_creation_includes_owner_id_and_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "schema_test.db"
            engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
            try:
                Base.metadata.create_all(engine)
                insp = inspect(engine)
                for table in ("conversations", "agent_tasks", "approval_requests"):
                    cols = {c["name"]: c for c in insp.get_columns(table)}
                    self.assertIn("owner_id", cols)
                    self.assertTrue(cols["owner_id"]["nullable"])
                    idx_cols = {
                        tuple(i["column_names"]) for i in insp.get_indexes(table)
                    }
                    self.assertIn(("owner_id",), idx_cols)
            finally:
                engine.dispose()

    def test_migration_0006_metadata_and_no_backfill(self) -> None:
        mod = _load_migration_module()
        self.assertEqual(mod.revision, "0006_add_owner_id_columns")
        self.assertEqual(mod.down_revision, "0005_user_role")

        source = _MIGRATION_PATH.read_text(encoding="utf-8")
        self.assertIn("ON DELETE" if False else 'ondelete="SET NULL"', source)
        self.assertNotIn("UPDATE ", source.upper())
        self.assertNotIn("INSERT ", source.upper())
        self.assertNotIn("DELETE FROM", source.upper())
        self.assertNotIn("DROP TABLE", source.upper())
        self.assertNotIn("nullable=False", source)


if __name__ == "__main__":
    unittest.main()

