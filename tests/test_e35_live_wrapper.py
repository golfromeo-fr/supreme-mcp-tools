"""Opt-in pytest integration of the E3.5 per-user data-plane isolation checks.

F20 (review 2026-12-03): tests/test_e35_data_plane.py is a manual live-server
script — pytest collects ZERO tests from it, so the mask/owner-scoping checks
never ran in the suite. This wrapper runs them as a real test WHEN explicitly
enabled (RUN_LIVE_E35=1) and the live launcher is reachable; otherwise it skips,
so the default suite stays hermetic. The script only creates run-tagged test
users/memories and cleans them up via the central API.
"""

import asyncio
import importlib
import os
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = str(ROOT / "tests")
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)


def _central_up() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 8200), timeout=1):
            return True
    except OSError:
        return False


def test_e35_data_plane_isolation_live():
    if os.environ.get("RUN_LIVE_E35") != "1":
        pytest.skip("set RUN_LIVE_E35=1 to run the live E3.5 isolation checks")
    if not _central_up():
        pytest.skip("live launcher (central 8200) not reachable")
    mod = importlib.import_module("test_e35_data_plane")
    rc = asyncio.run(mod.main())
    assert rc == 0, "E3.5 per-user data-plane isolation checks failed"
