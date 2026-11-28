"""Regression tests for Part 6: Cross-Tenant Takeover Prevention & Composite Keys."""

import os
import sqlite3
import tempfile

from cdm.context.session_manager import SessionManager
from cdm.retrieval.document_extractor import TenantDocumentManager
from cdm.memory.storage import SQLiteMemoryStorage


def test_same_session_id_across_tenants_isolated():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "mem.db")
        mgr = SessionManager(db_path=db_path)

        s_a = mgr.create_session(tenant_id="tenant_A", session_id="shared_sess_1", title="Tenant A Secret")
        s_b = mgr.create_session(tenant_id="tenant_B", session_id="shared_sess_1", title="Tenant B Secret")

        got_a = mgr.get_session("shared_sess_1", tenant_id="tenant_A")
        got_b = mgr.get_session("shared_sess_1", tenant_id="tenant_B")

        assert got_a is not None and got_a.title == "Tenant A Secret" and got_a.tenant_id == "tenant_A"
        assert got_b is not None and got_b.title == "Tenant B Secret" and got_b.tenant_id == "tenant_B"


def test_identical_file_bytes_across_tenants_isolated():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "docs.db")
        mgr = TenantDocumentManager(db_path=db_path)

        content = b"Identical enterprise policy document bytes for both tenants."
        meta_a, _ = mgr.index_uploaded_file(tenant_id="tenant_A", filename="policy_a.txt", file_bytes=content)
        meta_b, _ = mgr.index_uploaded_file(tenant_id="tenant_B", filename="policy_b.txt", file_bytes=content)

        assert meta_a.doc_id == meta_b.doc_id  # Same content hash -> same doc_id

        doc_a = mgr.get_document(meta_a.doc_id, tenant_id="tenant_A")
        doc_b = mgr.get_document(meta_b.doc_id, tenant_id="tenant_B")

        assert doc_a is not None and doc_a["filename"] == "policy_a.txt" and doc_a["tenant_id"] == "tenant_A"
        assert doc_b is not None and doc_b["filename"] == "policy_b.txt" and doc_b["tenant_id"] == "tenant_B"

        # Deleting tenant B's document must not delete tenant A's document
        assert mgr.delete_document(meta_b.doc_id, tenant_id="tenant_B") is True
        assert mgr.get_document(meta_a.doc_id, tenant_id="tenant_A") is not None


def test_legacy_single_pk_migration_preserves_data():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "legacy.db")
        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE conversation_sessions (
                session_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                turn_count INTEGER NOT NULL DEFAULT 0,
                goals_json TEXT NOT NULL DEFAULT '[]',
                constraints_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
        """)
        conn.execute("""
            INSERT INTO conversation_sessions VALUES (
                'sess_legacy', 'tenant_A', 'u1', 'Legacy Session', 1.0, 1.0, 2, '[]', '[]', '{}'
            );
        """)
        conn.commit()
        conn.close()

        mgr = SessionManager(db_path=db_path)
        legacy = mgr.get_session("sess_legacy", tenant_id="tenant_A")
        assert legacy is not None and legacy.title == "Legacy Session"

        # Tenant B can now create the same session_id without overwriting Tenant A
        mgr.create_session(tenant_id="tenant_B", session_id="sess_legacy", title="Tenant B New")
        assert mgr.get_session("sess_legacy", tenant_id="tenant_A").title == "Legacy Session"
        assert mgr.get_session("sess_legacy", tenant_id="tenant_B").title == "Tenant B New"


def test_memory_storage_composite_keys():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "mem_store.db")
        st = SQLiteMemoryStorage(db_path=db_path)
        st.insert_rule("RULE-1", "tenant_A", "finance", {"rule": "A"})
        st.insert_rule("RULE-1", "tenant_B", "finance", {"rule": "B"})
        assert st.get_rules_for_domain("tenant_A", "finance") == [{"rule": "A"}]
        assert st.get_rules_for_domain("tenant_B", "finance") == [{"rule": "B"}]
