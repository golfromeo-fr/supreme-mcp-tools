"""scripts/rename_tool.py — machine-local state migration after a tool rename.

Covers the repo-owned state migrations (tools_config.json, users.json,
per-tool <name>.json state, utcp-client.*, repo .env), the report-only
client-config scan, dry-run, idempotency, and CLI arg validation.
"""
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "rename_tool.py"


@pytest.fixture(scope="module")
def rt():
    spec = importlib.util.spec_from_file_location("rename_tool", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def env(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tools" / "oldmcp").mkdir(parents=True)
    home = tmp_path / "home"
    cfg = home / ".config" / "supreme-mcp-tools"
    cfg.mkdir(parents=True)
    return repo, cfg, home


def _run(rt, repo, cfg, home, old="oldmcp", new="newmcp", dry_run=False):
    out = io.StringIO()
    rc = rt.migrate(old, new, repo_root=repo, config_dir=cfg, home=home,
                    dry_run=dry_run, out=out)
    return rc, out.getvalue()


# --- tools_config.json ---------------------------------------------------------

def test_tools_config_renamed_and_backed_up(rt, env):
    repo, cfg, home = env
    path = cfg / "tools_config.json"
    path.write_text(json.dumps({
        "disabled_tools": {"oldmcp": ["a"], "simplemcp": ["b"]},
        "tools": {"oldmcp": ["t1", "t2"]},
        "version": 1,
    }))
    rc, out = _run(rt, repo, cfg, home)
    assert rc == 0 and "tools_config.json" in out
    data = json.loads(path.read_text())
    assert "oldmcp" not in data["disabled_tools"]
    assert data["disabled_tools"]["newmcp"] == ["a"]
    assert data["disabled_tools"]["simplemcp"] == ["b"]
    assert data["tools"]["newmcp"] == ["t1", "t2"]
    assert list(cfg.glob("tools_config.json.bak-*"))


def test_tools_config_merges_when_new_key_already_exists(rt, env):
    repo, cfg, home = env
    path = cfg / "tools_config.json"
    path.write_text(json.dumps({
        "disabled_tools": {"oldmcp": ["a"], "newmcp": ["b"]},
        "tools": {"oldmcp": ["t1"], "newmcp": ["t2"]},
        "version": 1,
    }))
    _run(rt, repo, cfg, home)
    data = json.loads(path.read_text())
    assert data["disabled_tools"]["newmcp"] == ["b", "a"]
    assert "oldmcp" not in data["disabled_tools"]
    assert data["tools"]["newmcp"] == ["t2", "t1"]


# --- users.json ----------------------------------------------------------------

def test_users_servers_and_masked_functions_renamed(rt, env):
    repo, cfg, home = env
    path = cfg / "users.json"
    path.write_text(json.dumps({
        "version": 1,
        "users": {
            "alice": {"servers": ["oldmcp", "simplemcp"], "masked_functions": {"oldmcp": ["x"]}},
            "bob": {"servers": ["simplemcp"], "masked_functions": {}},
        },
    }))
    rc, out = _run(rt, repo, cfg, home)
    assert "users.json" in out
    data = json.loads(path.read_text())
    alice = data["users"]["alice"]
    assert alice["servers"] == ["newmcp", "simplemcp"]
    assert "oldmcp" not in alice["masked_functions"] and alice["masked_functions"]["newmcp"] == ["x"]
    assert data["users"]["bob"]["servers"] == ["simplemcp"]


# --- per-tool state -------------------------------------------------------------

def test_per_tool_state_renamed(rt, env):
    repo, cfg, home = env
    (cfg / "oldmcp.json").write_text(json.dumps({
        "mutations": [{"extension": "cache_config", "params": {"ttl": 10}, "timestamp": 1}],
    }))
    rc, out = _run(rt, repo, cfg, home)
    assert "oldmcp.json -> newmcp.json" in out
    assert not (cfg / "oldmcp.json").exists()
    assert json.loads((cfg / "newmcp.json").read_text())["mutations"]
    assert list(cfg.glob("oldmcp.json.bak-*"))


def test_per_tool_state_merges_mutations(rt, env):
    repo, cfg, home = env
    (cfg / "oldmcp.json").write_text(json.dumps({
        "mutations": [{"extension": "e1", "params": {}, "timestamp": 1}],
    }))
    (cfg / "newmcp.json").write_text(json.dumps({
        "mutations": [{"extension": "e2", "params": {}, "timestamp": 2}],
    }))
    _run(rt, repo, cfg, home)
    merged = json.loads((cfg / "newmcp.json").read_text())["mutations"]
    assert [m["extension"] for m in merged] == ["e1", "e2"]
    assert not (cfg / "oldmcp.json").exists()


# --- repo .env ------------------------------------------------------------------

def test_dotenv_rewrite(rt, env):
    repo, cfg, home = env
    envfile = repo / ".env"
    envfile.write_text(
        "# comment webmcp stays untouched\n"
        "OLDMCP_API_KEY=secret1\n"
        "UTCP_OLDMCP_API_KEY=secret2\n"
        "STARTLAUNCHER_TOOLS=oldmcp,simplemcp\n"
        'OPENCODE_MCP_TOOLS="oldmcp simplemcp"\n'
        "UNRELATED=keep-oldmcp-untouched\n"
    )
    rc, out = _run(rt, repo, cfg, home)
    assert ".env" in out
    text = envfile.read_text()
    assert "# comment webmcp stays untouched" in text
    assert "NEWMCP_API_KEY=secret1" in text
    assert "UTCP_NEWMCP_API_KEY=secret2" in text
    assert "STARTLAUNCHER_TOOLS=newmcp,simplemcp" in text
    assert 'OPENCODE_MCP_TOOLS="newmcp simplemcp"' in text
    assert "UNRELATED=keep-oldmcp-untouched" in text


def test_dotenv_underscore_tool_utcp_namespaced_var(rt, env):
    repo, cfg, home = env
    envfile = repo / ".env"
    envfile.write_text(
        "old__tool_UTCP_OLD_TOOL_API_KEY=secret\n"
        "UTCP_OLD_TOOL_API_KEY=secret\n"
    )
    _run(rt, repo, cfg, home, old="old_tool", new="new_tool")
    text = envfile.read_text()
    assert "new__tool_UTCP_NEW_TOOL_API_KEY=secret" in text
    assert "UTCP_NEW_TOOL_API_KEY=secret" in text
    assert "OLD_TOOL" not in text


# --- utcp-client.* --------------------------------------------------------------

def test_utcp_client_json_and_env_rewritten(rt, env):
    repo, cfg, home = env
    (cfg / "utcp-client.json").write_text(json.dumps({
        "load_variables_from": [{"variable_loader_type": "dotenv", "env_file_path": "x"}],
        "manual_call_templates": [{
            "name": "oldmcp",
            "call_template_type": "http",
            "url": "http://127.0.0.1:8001/utcp",
            "auth": {"auth_type": "api_key", "api_key": "${UTCP_OLDMCP_API_KEY}",
                     "var_name": "X-API-Key", "location": "header"},
        }, {"name": "simplemcp", "auth": {"api_key": "${UTCP_SIMPLEMCP_API_KEY}"}}],
    }, indent=2))
    (cfg / "utcp-client.env").write_text(
        "UTCP_SIMPLEMCP_API_KEY=k1\n"
        "UTCP_OLDMCP_API_KEY=k2\n"
        "oldmcp_UTCP_OLDMCP_API_KEY=k2\n"
    )
    _run(rt, repo, cfg, home)
    data = json.loads((cfg / "utcp-client.json").read_text())
    tpl = data["manual_call_templates"][0]
    assert tpl["name"] == "newmcp"
    assert tpl["auth"]["api_key"] == "${UTCP_NEWMCP_API_KEY}"
    assert data["manual_call_templates"][1]["name"] == "simplemcp"
    env_text = (cfg / "utcp-client.env").read_text()
    assert "UTCP_NEWMCP_API_KEY=k2" in env_text
    assert "newmcp_UTCP_NEWMCP_API_KEY=k2" in env_text
    assert "OLDMCP" not in env_text


# --- dry run / idempotency --------------------------------------------------------

def test_dry_run_writes_nothing(rt, env):
    repo, cfg, home = env
    path = cfg / "tools_config.json"
    original = json.dumps({"disabled_tools": {"oldmcp": ["a"]}, "tools": {}, "version": 1})
    path.write_text(original)
    rc, out = _run(rt, repo, cfg, home, dry_run=True)
    assert rc == 0
    assert "[dry-run]" in out
    assert path.read_text() == original
    assert not list(cfg.glob("*.bak-*"))


def test_second_run_is_idempotent(rt, env):
    repo, cfg, home = env
    path = cfg / "tools_config.json"
    path.write_text(json.dumps({"disabled_tools": {"oldmcp": ["a"]}, "tools": {}, "version": 1}))
    _run(rt, repo, cfg, home)
    backups_after_first = sorted(cfg.glob("*.bak-*"))
    rc, out = _run(rt, repo, cfg, home)
    assert rc == 0
    assert "no repo-owned state needed renaming" in out
    assert sorted(cfg.glob("*.bak-*")) == backups_after_first


# --- report-only checks -------------------------------------------------------------

def test_client_configs_reported_but_not_edited(rt, env):
    repo, cfg, home = env
    kilo = home / ".config" / "kilo" / "kilo.jsonc"
    kilo.parent.mkdir(parents=True)
    original = '{\n  "mcp": {\n    "oldmcp": {"type": "remote"}\n  }\n}\n'
    kilo.write_text(original)
    rc, out = _run(rt, repo, cfg, home)
    assert "client configs still mention 'oldmcp'" in out
    assert "kilo.jsonc" in out
    assert kilo.read_text() == original
    assert not list(kilo.parent.glob("*.bak-*"))


def test_stale_tools_dir_reported(rt, env):
    repo, cfg, home = env
    (repo / "tools" / "oldmcp" / "config.json").write_text("{}")
    rc, out = _run(rt, repo, cfg, home)
    assert "stale tools/oldmcp/" in out


def test_missing_state_is_fine(rt, env):
    repo, cfg, home = env
    rc, out = _run(rt, repo, cfg, home)
    assert rc == 0
    assert "no repo-owned state needed renaming" in out


# --- CLI ----------------------------------------------------------------------------

def test_cli_dry_run_smoke(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tools" / "oldmcp").mkdir(parents=True)
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    (cfg / "tools_config.json").write_text(json.dumps({"disabled_tools": {"oldmcp": ["a"]}}))
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "oldmcp", "newmcp", "--dry-run",
         "--repo-root", str(repo), "--config-dir", str(cfg), "--home", str(home)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0
    assert "[dry-run]" in proc.stdout
    assert "oldmcp" in json.loads((cfg / "tools_config.json").read_text())["disabled_tools"]


def test_cli_rejects_same_and_invalid_names(tmp_path):
    for args in (["oldmcp", "oldmcp"], ["oldmcp", "Bad Name"]):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), *args, "--repo-root", str(tmp_path),
             "--config-dir", str(tmp_path), "--home", str(tmp_path)],
            capture_output=True, text=True,
        )
        assert proc.returncode != 0
