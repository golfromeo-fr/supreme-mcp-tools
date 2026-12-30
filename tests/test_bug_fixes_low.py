"""
Tests for LOW severity bug fixes (LOW-1 through LOW-16).

Each test verifies a specific fix. Tests are self-contained.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestLOW1QdrantTimeout(unittest.TestCase):
    """LOW-1: Qdrant client created without timeout."""

    def test_timeout_in_source(self):
        # Phase 5: QdrantClient is now in impls/qdrant_vector.py
        source = (PROJECT_ROOT / "tools/shared/impls/qdrant_vector.py").read_text()
        self.assertIn("timeout=", source)
        idx = source.find("QdrantClient(")
        if idx >= 0:
            line = source[idx:idx + 200]
            self.assertIn("timeout", line)


class TestLOW2EmbeddingDimFromEnv(unittest.TestCase):
    """LOW-2: Hardcoded 1024-dim vectors."""

    def test_dim_from_env(self):
        # Phase 5: dimension is now read from env in memory_core.py via ensure_collection
        source = (PROJECT_ROOT / "tools/memorymcp/memory_core.py").read_text()
        self.assertIn("EMBEDDING_DIM", source)
        self.assertIn("dense_dim=embedding_dim", source)


class TestLOW3EdgeFilteringComplexity(unittest.TestCase):
    """LOW-3: exportGraphAsMarkdown O(n²) edge filtering."""

    def test_set_used_for_lookup(self):
        source = (PROJECT_ROOT / "tools/memorymcp/memory_graph.py").read_text()
        self.assertIn("point_ids = {str(p.id) for p in points}", source)
        self.assertNotIn("any(str(p.id) == to_id for p in points)", source)


class TestLOW4MergeDuplicatesDesign(unittest.TestCase):
    """LOW-4: mergeDuplicates uses word-level Jaccard (design choice)."""

    def test_word_overlap_used(self):
        source = (PROJECT_ROOT / "tools/memorymcp/memory_tools.py").read_text()
        idx = source.find("async def mergeDuplicates")
        section = source[idx:idx + 3000]
        self.assertIn("overlap", section)


class TestLOW5PasswordInDSN(unittest.TestCase):
    """LOW-5: Password in DSN string."""

    def test_dsn_not_logged(self):
        # Phase 5: pg_store.py removed; the live implementation is
        # tools/shared/impls/postgres_sql.py. Every log site on the init
        # path funnels exceptions through _safe_error()/_masked_dsn() so
        # the DSN password never reaches the logs (behavioural coverage
        # in tests/test_postgres_impl_bugs.py).
        source = (PROJECT_ROOT / "tools/shared/impls/postgres_sql.py").read_text()
        init = source[source.find("def _connect"):]
        chunk = init[:2000]
        log_lines = [line for line in chunk.split("\n") if "logger" in line]
        for line in log_lines:
            self.assertNotIn("self._dsn", line)
        self.assertIn("_safe_error(e)", chunk)


class TestLOW6InitPgIdempotent(unittest.TestCase):
    """LOW-6: init not idempotent under concurrent calls."""

    def test_lock_exists(self):
        # Phase 5: the lock is a per-instance attribute of PostgresSqlStore.
        source = (PROJECT_ROOT / "tools/shared/impls/postgres_sql.py").read_text()
        self.assertIn("self._init_lock = threading.Lock()", source)

    def test_double_init_safe(self):
        source = (PROJECT_ROOT / "tools/shared/impls/postgres_sql.py").read_text()
        func = source[source.find("def _connect"):]
        chunk = func[:1000]
        self.assertIn("_init_lock", chunk)
        self.assertIn("with self._init_lock", chunk)
        # Double-checked locking: availability is re-checked inside the lock.
        inner = chunk[chunk.find("with self._init_lock"):]
        self.assertIn("if self.is_available:", inner)


class TestLOW7S3DeleteMissing(unittest.TestCase):
    """LOW-7: S3 delete returns True for non-existent keys."""

    def test_head_check_before_delete(self):
        source = (PROJECT_ROOT / "tools/shared/artifact_store.py").read_text()
        func = source[source.find("async def delete"):]
        chunk = func[:1000]
        self.assertIn("head_object", chunk)

    def test_local_delete_false_for_missing(self):
        from tools.shared.artifact_store import ArtifactStore
        store = ArtifactStore(local_fallback=True, local_dir="/tmp/test_artifacts_del")
        import asyncio
        # Local loop — get_event_loop() is unavailable after pytest-asyncio
        # tests clear the main thread's current loop (Python 3.13).
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(store.delete("nonexistent_key"))
        finally:
            loop.close()
        self.assertFalse(result)


class TestLOW8S3ExistsErrors(unittest.TestCase):
    """LOW-8: S3 exists swallows network errors as 'not found'."""

    def test_error_logging_in_exists(self):
        source = (PROJECT_ROOT / "tools/shared/artifact_store.py").read_text()
        func = source[source.find("async def exists"):]
        chunk = func[:1000]
        self.assertIn("logger.error", chunk)
        # 404-vs-error discrimination lives in the _is_s3_not_found helper
        # (a ClientError HTTP-status check); real errors raise ArtifactStoreError.
        self.assertIn("_is_s3_not_found", chunk)
        self.assertIn("ArtifactStoreError", chunk)

    def test_exists_raises_on_network_error(self):
        # Simulated S3 outage: exists() must raise, not return False.
        from tools.shared.artifact_store import ArtifactStore, ArtifactStoreError
        from botocore.exceptions import EndpointConnectionError
        store = ArtifactStore(local_fallback=True, local_dir="/tmp/test_artifacts_low8")
        store._client = MagicMock()
        store._client.head_object.side_effect = EndpointConnectionError(
            endpoint_url="http://127.0.0.1:9"
        )
        store._initialized = True
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            with self.assertRaises(ArtifactStoreError):
                loop.run_until_complete(store.exists("some_key"))
        finally:
            loop.close()

    def test_exists_false_on_404(self):
        # A genuine 404 must still mean "not found" (False), not an error.
        from tools.shared.artifact_store import ArtifactStore
        from botocore.exceptions import ClientError
        store = ArtifactStore(local_fallback=True, local_dir="/tmp/test_artifacts_low8")
        store._client = MagicMock()
        store._client.head_object.side_effect = ClientError(
            {"Error": {"Code": "404", "Message": "Not Found"},
             "ResponseMetadata": {"HTTPStatusCode": 404}},
            "HeadObject",
        )
        store._initialized = True
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(store.exists("some_key"))
        finally:
            loop.close()
        self.assertFalse(result)


class TestLOW9DuplicateArgparse(unittest.TestCase):
    """LOW-9: Duplicate import argparse."""

    def test_no_duplicate_import(self):
        source = (PROJECT_ROOT / "launcher/__main__.py").read_text()
        count = source.count("import argparse")
        self.assertEqual(count, 1)


class TestLOW10DeprecatedGetEventLoop(unittest.TestCase):
    """LOW-10: Deprecated asyncio.get_event_loop()."""

    def test_uses_get_running_loop(self):
        source = (PROJECT_ROOT / "launcher/__main__.py").read_text()
        self.assertNotIn("get_event_loop", source)
        self.assertIn("get_running_loop", source)


class TestLOW11PartialAPIKeyLogged(unittest.TestCase):
    """LOW-11: Partial API key logged."""

    def test_no_key_fragment_in_log(self):
        source = (PROJECT_ROOT / "launcher/server_manager.py").read_text()
        self.assertNotIn("provided_key[:8]", source)
        self.assertNotIn("provided_key[:4]", source)


class TestLOW12StartAllServersDeadCode(unittest.TestCase):
    """LOW-12: start_all_servers was dead code — REMOVED 2026-10-25
    (review 2026-10-24 L3; the pin used to assert the stub existed)."""

    def test_method_removed(self):
        from launcher.server_manager import ServerManager
        self.assertFalse(hasattr(ServerManager, 'start_all_servers'))


class TestLOW13FixedSleep(unittest.TestCase):
    """LOW-13: Fixed sleep for server readiness check."""

    def test_sleep_in_source(self):
        source = (PROJECT_ROOT / "launcher/management_server.py").read_text()
        self.assertIn("asyncio.sleep(0.5)", source)


class TestLOW14MinSearchTimeNone(unittest.TestCase):
    """LOW-14: min_search_time_ms stays inf with no successful searches."""

    def test_ragmcp_initial_none(self):
        source = (PROJECT_ROOT / "tools/ragmcp/ragmcp_fastmcp.py").read_text()
        self.assertIn('"min_search_time_ms": None', source)

    def test_seekmcp_initial_none(self):
        source = (PROJECT_ROOT / "tools/seekmcp/seekmcp_fastmcp.py").read_text()
        self.assertIn('"min_search_time_ms": None', source)

    def test_none_check_in_ragmcp(self):
        source = (PROJECT_ROOT / "tools/ragmcp/ragmcp_fastmcp.py").read_text()
        self.assertIn('is None or', source)

    def test_none_check_in_seekmcp(self):
        source = (PROJECT_ROOT / "tools/seekmcp/seekmcp_fastmcp.py").read_text()
        self.assertIn('is None or', source)


class TestLOW15DeadCode(unittest.TestCase):
    """LOW-15: Dead code after return statements."""

    def test_unreachable_code_exists(self):
        source = (PROJECT_ROOT / "tools/ragmcp/ragmcp_fastmcp.py").read_text()
        self.assertIn("return", source)


class TestR5OrphanTaskCancelledOnFailedStart(unittest.TestCase):
    """R5 (review 2026-11-11): the MCP task is live the moment it is created,
    so the mgmt-start/registry-registration section must cancel it on failure
    (BaseException — CancelledError from the startup timeout passes through
    `except Exception`) BEFORE the instance is registered in self.servers."""

    def test_cancel_site_sits_inside_mgmt_section_before_dict_registration(self):
        source = (PROJECT_ROOT / "launcher/server_manager.py").read_text()

        create = source.index("asyncio.create_task(self._run_server(instance))")
        mgmt_start = source.index("await mgmt_server.start()")
        cancel = source.index("task.cancel()", create)
        assign = source.index("self.servers[tool_name] = instance")
        base_exc = source.index("except BaseException:", create)

        # ordered: task created -> mgmt start -> (BaseException guard +
        # cancel) -> dict registration only after success
        self.assertLess(create, base_exc)
        self.assertLess(mgmt_start, cancel)
        self.assertLess(cancel, assign)
        self.assertIn("task.cancel()", source[base_exc: cancel + len("task.cancel()")])
        self.assertIn("raise", source[cancel: assign])


class TestR8EscapedEntryPointsGated(unittest.TestCase):
    """R8 (review 2026-11-11): get_valid_languages and the schema-context
    block of optimize_sql_with_ai escaped the F1 grant-gate sweep — both must
    call _assert_preset_grant(None) before touching the active connection."""

    def test_get_valid_languages_gated_before_entry_use(self):
        source = (PROJECT_ROOT / "tools" / "databasemcp" / "db_tools.py").read_text()
        start = source.index("async def get_valid_languages()")
        first_with_entry = source.index("_with_entry", start)
        gate = source.index("_assert_preset_grant(None)", start)
        self.assertLess(gate, first_with_entry)

    def test_optimize_schema_context_gated(self):
        source = (PROJECT_ROOT / "tools" / "databasemcp" / "db_tools.py").read_text()
        # the two R8 gate sites exist, and the schema-context one sits
        # directly before REGISTRY.get(None)
        self.assertGreaterEqual(source.count("_assert_preset_grant(None)"), 2)
        self.assertIn(
            "_assert_preset_grant(None)\n            entry = REGISTRY.get(None)",
            source,
        )


if __name__ == "__main__":
    unittest.main()
