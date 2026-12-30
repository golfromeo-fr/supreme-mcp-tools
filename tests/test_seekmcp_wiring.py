"""seekmcp wiring: rename completeness after the webmcp → seekmcp rename.

Mirrors tests/test_databasemcp_wiring.py (the oraclemcp guard): ports.json
assignments, tool dir layout, and zero stale 'webmcp' references in the
tracked config/ and launcher/ trees.
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_ports_json_assignments():
    ports = json.loads((PROJECT_ROOT / "config" / "ports.json").read_text())
    assert ports["assignments"]["mcp"]["seekmcp"] == 8001
    assert ports["assignments"]["mgmt"]["seekmcp"] == 8101


def test_tool_dir_layout():
    assert (PROJECT_ROOT / "tools" / "seekmcp" / "seekmcp_fastmcp.py").is_file()
    assert (PROJECT_ROOT / "tools" / "seekmcp" / "config.example.json").is_file()
    assert not (PROJECT_ROOT / "tools" / "webmcp").exists()


def test_tracked_configs_have_no_webmcp():
    """No stale 'webmcp' names left in tracked config/ or launcher/ code."""
    excluded = ("ex-webmcp", "as webmcp", "former webmcp", "formerly webmcp")
    hits = []
    for base in ("config", "launcher"):
        for path in (PROJECT_ROOT / base).rglob("*"):
            if path.is_file() and path.suffix in (".json", ".py") and "__pycache__" not in str(path):
                text = path.read_text(errors="replace")
                for lineno, line in enumerate(text.splitlines(), 1):
                    if "webmcp" in line and not any(x in line for x in excluded):
                        hits.append(f"{path}:{lineno}")
    assert hits == [], f"stale webmcp references: {hits}"
