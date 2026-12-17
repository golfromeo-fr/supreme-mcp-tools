"""
Tests for the migration tool.

Tests:
- JSONL export/import round-trip (Turso → file → Turso → verify)
- __collection_metadata__ filtering (R2)
- Verify command (parity check)
- Schema version in meta header (R11)

Uses in-memory libSQL — no network, no containers.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

try:
    import libsql_experimental  # noqa: F401
    HAS_LIBSQL = True
except ImportError:
    HAS_LIBSQL = False

pytestmark = pytest.mark.skipif(not HAS_LIBSQL, reason="libsql_experimental not installed")


@pytest.fixture
def source_sql_store():
    """Create a TursoSqlStore with test data."""
    from shared.impls.turso_sql import TursoSqlStore
    store = TursoSqlStore(url="file::memory:")
    for i in range(10):
        store.upsert_memory(
            f"uuid-{i}",
            f"memory text {i} about python and databases",
            "concept" if i % 2 == 0 else "code_pattern",
            "agent",
            ["flask"] if i % 3 == 0 else [],
            f"/path/{i}.py" if i % 2 == 0 else None,
            None,
            "agent-1",
            "low",
            "auto-delete",
        )
    yield store


@pytest.fixture
def source_vector_store():
    """Create a TursoVectorStore with test data."""
    from shared.impls.turso_vector import TursoVectorStore
    from shared.store_models import PointStruct
    store = TursoVectorStore(url="file::memory:")
    store.ensure_collection("test_coll", dense_dim=4)
    store.upsert("test_coll", [
        PointStruct(
            id=f"vec-{i}",
            vector=[0.1 * i, 0.2 * i, 0.3 * i, 0.4 * i],
            payload={"text": f"chunk {i}", "filePath": f"/src/file{i}.py"},
        )
        for i in range(1, 6)
    ])
    # Insert a __collection_metadata__ point (should be filtered on export)
    store.upsert("test_coll", [
        PointStruct(
            id="__collection_metadata__",
            vector=[0.0, 0.0, 0.0, 0.0],
            payload={"_is_metadata": True, "embedding_model": "bge-m3"},
        )
    ])
    yield store


class TestJsonlExportImport:
    """Test JSONL export/import round-trip."""

    def test_sql_round_trip(self, source_sql_store, tmp_path):
        """Export SQL data → JSONL → import into fresh Turso → verify IDs match."""
        from shared.impls.turso_sql import TursoSqlStore
        from shared.migrate_store import cmd_export, cmd_import
        import argparse
        import shared.migrate_store as ms

        jsonl_path = str(tmp_path / "export.jsonl")

        # Export from source (monkey-patch _resolve_backend)
        original_resolve = ms._resolve_backend
        ms._resolve_backend = lambda spec: (source_sql_store, None)
        try:
            cmd_export(argparse.Namespace(
                backend="turso+turso", out=jsonl_path, progress_every=None,
            ))
        finally:
            ms._resolve_backend = original_resolve

        # Verify JSONL has expected structure
        with open(jsonl_path) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        assert any(l.get("_meta", {}).get("kind") == "sql" for l in lines)
        assert sum(1 for l in lines if "_sql" in l) == 10

        # Import into fresh store
        dest = TursoSqlStore(url="file::memory:")
        ms._resolve_backend = lambda spec: (dest, None)
        try:
            cmd_import(argparse.Namespace(
                backend="turso+turso", **{"in": jsonl_path},
                progress_every=None, backup_before=False,
            ))
        finally:
            ms._resolve_backend = original_resolve

        # Verify parity
        source_ids = set(source_sql_store.get_all_memory_ids())
        dest_ids = set(dest.get_all_memory_ids())
        assert source_ids == dest_ids

    def test_vector_round_trip(self, source_vector_store, tmp_path):
        """Export vector data → JSONL → import into fresh Turso → verify."""
        from shared.impls.turso_vector import TursoVectorStore
        from shared.migrate_store import cmd_export, cmd_import
        import argparse

        jsonl_path = str(tmp_path / "vec_export.jsonl")

        # Export (only vector data — monkey-patch to skip SQL)
        import shared.migrate_store as ms
        original_resolve = ms._resolve_backend
        ms._resolve_backend = lambda spec: (None, source_vector_store)
        try:
            cmd_export(argparse.Namespace(
                backend="turso+turso", out=jsonl_path, progress_every=None,
            ))
        finally:
            ms._resolve_backend = original_resolve

        # Verify JSONL structure
        with open(jsonl_path) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        assert any(l.get("_meta", {}).get("kind") == "vector" for l in lines)
        vec_lines = [l for l in lines if "_vec" in l]
        # 5 real points + 0 metadata (R2: filtered)
        assert len(vec_lines) == 5
        # R2: __collection_metadata__ should NOT be in export
        assert all(l["id"] != "__collection_metadata__" for l in vec_lines)

        # Import into fresh store
        dest = TursoVectorStore(url="file::memory:")
        ms._resolve_backend = lambda spec: (None, dest)
        try:
            cmd_import(argparse.Namespace(
                backend="turso+turso", **{"in": jsonl_path},
                progress_every=None, backup_before=False,
            ))
        finally:
            ms._resolve_backend = original_resolve

        # Verify parity
        source_info = source_vector_store.get_collection("test_coll")
        dest_info = dest.get_collection("test_coll")
        # Source has 6 (5 real + 1 metadata), dest has 5 (metadata filtered)
        assert dest_info.points_count == 5


class TestMetadataFiltering:
    """R2: __collection_metadata__ must be filtered on export."""

    def test_metadata_not_in_export(self, source_vector_store, tmp_path):
        """The __collection_metadata__ point must not appear in export JSONL."""
        from shared.migrate_store import cmd_export
        import argparse

        jsonl_path = str(tmp_path / "meta_test.jsonl")

        import shared.migrate_store as ms
        original_resolve = ms._resolve_backend
        ms._resolve_backend = lambda spec: (None, source_vector_store)
        try:
            cmd_export(argparse.Namespace(
                backend="turso+turso", out=jsonl_path, progress_every=None,
            ))
        finally:
            ms._resolve_backend = original_resolve

        with open(jsonl_path) as f:
            for line in f:
                record = json.loads(line)
                if "_vec" in record:
                    assert record["id"] != "__collection_metadata__", \
                        "R2 violation: __collection_metadata__ found in export"


class TestSchemaVersion:
    """R11: schema_version must be present in meta headers."""

    def test_sql_meta_has_schema_version(self, source_sql_store, tmp_path):
        from shared.migrate_store import cmd_export
        import argparse
        import shared.migrate_store as ms

        jsonl_path = str(tmp_path / "schema_test.jsonl")
        original_resolve = ms._resolve_backend
        ms._resolve_backend = lambda spec: (source_sql_store, None)
        try:
            cmd_export(argparse.Namespace(
                backend="turso+turso", out=jsonl_path, progress_every=None,
            ))
        finally:
            ms._resolve_backend = original_resolve

        with open(jsonl_path) as f:
            for line in f:
                record = json.loads(line)
                if "_meta" in record and record["_meta"]["kind"] == "sql":
                    assert "schema_version" in record["_meta"]
                    assert record["_meta"]["schema_version"] == 1
                    return
        pytest.fail("No SQL meta header found")


class TestVerifyCommand:
    """Test the verify command."""

    def test_verify_parity_pass(self, source_sql_store):
        """Two stores with same IDs should pass verification."""
        from shared.impls.turso_sql import TursoSqlStore
        from shared.migrate_store import cmd_verify
        import argparse

        # Create dest with same data
        dest = TursoSqlStore(url="file::memory:")
        for i in range(10):
            dest.upsert_memory(
                f"uuid-{i}",
                f"memory text {i} about python and databases",
                "concept" if i % 2 == 0 else "code_pattern",
                "agent",
                ["flask"] if i % 3 == 0 else [],
                None, None, "agent-1", "low", "auto-delete",
            )

        import shared.migrate_store as ms
        original_resolve = ms._resolve_backend
        ms._resolve_backend = lambda spec: (
            (source_sql_store, None) if spec == "left+turso" else (dest, None)
        )
        try:
            # Should not raise (parity passes)
            cmd_verify(argparse.Namespace(left="left+turso", right="right+turso"))
        except SystemExit as e:
            assert e.code == 0, f"Verify failed unexpectedly: {e}"
        finally:
            ms._resolve_backend = original_resolve

    def test_verify_parity_fail(self, source_sql_store):
        """Two stores with different IDs should fail verification."""
        from shared.impls.turso_sql import TursoSqlStore
        from shared.migrate_store import cmd_verify
        import argparse

        dest = TursoSqlStore(url="file::memory:")
        # Only add 5 records (source has 10)
        for i in range(5):
            dest.upsert_memory(
                f"uuid-{i}", f"text {i}", "concept",
                "agent", [], None, None, "a", "low", "auto-delete",
            )

        import shared.migrate_store as ms
        original_resolve = ms._resolve_backend
        ms._resolve_backend = lambda spec: (
            (source_sql_store, None) if spec == "left+turso" else (dest, None)
        )
        try:
            cmd_verify(argparse.Namespace(left="left+turso", right="right+turso"))
            pytest.fail("Verify should have failed")
        except SystemExit as e:
            assert e.code == 1, f"Verify should exit 1 on mismatch, got {e.code}"
        finally:
            ms._resolve_backend = original_resolve


class TestLaneAwareExport:
    """P2 lanes: list_collections() returns the ORIGINAL (un-sanitized) name
    for both base and lane-named collections, so the migration CLI
    transparently covers them. The lane's own ensure_collection is what
    creates the sanitized table; the mapping is reverse-resolved here.
    Without this, a base + <base>-<provider-model-dim> setup would
    silently miss the lane on export/import — pinning it so the next
    indexer change can't regress the migration contract."""

    def test_lane_collections_are_listed_by_original_name(self):
        from shared.impls.turso_vector import TursoVectorStore
        from shared.store_models import PointStruct
        store = TursoVectorStore(url="file::memory:")
        # base + a lane-named collection (dash and dot, both must round-trip)
        store.ensure_collection("memory-store", dense_dim=4)
        store.ensure_collection("memory-store-local-bge-m3-1024", dense_dim=4)
        store.upsert("memory-store", [PointStruct(id="1", vector=[0.1]*4, payload={"text": "a"})])
        store.upsert("memory-store-local-bge-m3-1024",
                     [PointStruct(id="1", vector=[0.1]*4, payload={"text": "b"})])
        listed = store.list_collections()
        assert "memory-store" in listed
        assert "memory-store-local-bge-m3-1024" in listed
        # and the sanitized aliases are NOT what callers see
        assert "memory_store" not in listed
        assert "memory_store_local_bge_m3_1024" not in listed


class TestSqlImportKeepsLifecycle:
    """N5 (review 2026-12-03).

    ``bulk_upsert`` wrote the 11 fields of a FRESH store, so every migrated
    memory came back with ``created_at = now`` and ``usage_count = 0``:
    getMemory reported wrong dates, and decay_memories (which ANDs on age)
    could not expire anything for another full TTL. The export already
    carried the values — the import dropped them.
    """

    OLD = "2025-11-01T12:00:00Z"          # ~400 days before the review
    TOUCHED = "2025-11-10T08:00:00Z"

    def _seeded_source(self):
        from shared.impls.turso_sql import TursoSqlStore
        src = TursoSqlStore(url="file::memory:")
        src.upsert_memory("uuid-life", "old note about flask", "concept", "agent_action",
                          ["flask"], None, None, "agent-1", "low", "auto-delete")
        # set the lifecycle columns directly — NOT through the code under test
        src.execute(
            "UPDATE memories SET usage_count = ?, created_at = ?, last_accessed = ? WHERE id = ?",
            (7, self.OLD, self.TOUCHED, "uuid-life"),
        )
        return src

    def _round_trip(self, tmp_path, monkeypatch, src):
        import argparse
        import shared.migrate_store as ms
        jsonl = str(tmp_path / "sql.jsonl")
        monkeypatch.setattr(ms, "_resolve_backend", lambda spec: (src, None))
        ms.cmd_export(argparse.Namespace(backend="turso+turso", out=jsonl, progress_every=None))
        from shared.impls.turso_sql import TursoSqlStore
        dst = TursoSqlStore(url="file::memory:")
        monkeypatch.setattr(ms, "_resolve_backend", lambda spec: (dst, None))
        ms.cmd_import(argparse.Namespace(backend="turso+turso", **{"in": jsonl},
                                         progress_every=None, backup_before=False))
        return dst

    def test_turso_round_trip_restores_lifecycle_columns(self, tmp_path, monkeypatch):
        import shared.tidy_state
        monkeypatch.setattr(shared.tidy_state, "clear_state", lambda: None)
        dst = self._round_trip(tmp_path, monkeypatch, self._seeded_source())
        # read with execute(): get_memory() bumps usage_count / last_accessed
        row = dst.execute(
            "SELECT usage_count, created_at, last_accessed FROM memories WHERE id = ?",
            ("uuid-life",),
        ).fetchone()
        assert tuple(row) == (7, self.OLD, self.TOUCHED)

    def test_migrated_memory_is_still_decay_eligible(self, tmp_path, monkeypatch):
        import shared.tidy_state
        monkeypatch.setattr(shared.tidy_state, "clear_state", lambda: None)
        dst = self._round_trip(tmp_path, monkeypatch, self._seeded_source())
        # 400 days old, used 7 times, non-permanent → past TTL: must expire
        assert dst.decay_memories(ttl_days=30, min_usage_count=10) == 1
        assert dst.get_all_memory_ids() == []

    def test_pg_restore_statement_shape(self):
        """No PG in the suite: pin the statement the PG impl will send."""
        import contextlib
        from shared.impls.postgres_sql import PostgresSqlStore
        sent = []

        class _Conn:
            def execute(self, sql, params):
                sent.append((sql, params))

        store = PostgresSqlStore.__new__(PostgresSqlStore)
        store._pool = type("_Pool", (), {"connection": lambda self: contextlib.nullcontext(_Conn())})()
        store._restore_lifecycle("abc", {
            "usage_count": 3, "created_at": "2026-01-02 03:04:05+00:00", "last_accessed": None})
        assert sent == [(
            "UPDATE memories SET usage_count = %s, created_at = %s::timestamptz, "
            "last_accessed = %s::timestamptz WHERE id = %s::uuid",
            (3, "2026-01-02 03:04:05+00:00", None, "abc"),
        )]
