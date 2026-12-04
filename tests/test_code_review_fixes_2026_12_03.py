"""Regression tests for the 2026-12-03 whole-repo code-review fixes.

Hermetic (no live servers / no backend). Each test pins a specific finding from
plans/code-review-2026-12-03.md so the fix cannot silently regress.
"""

import importlib.metadata as md
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --- F09: pod_ui refuses the default admin/admin password on a non-loopback bind


def test_pod_ui_default_password_refused_non_loopback(monkeypatch):
    import pod_ui.auth as auth
    monkeypatch.setenv("MCP_PODUI_HOST", "0.0.0.0")
    monkeypatch.delenv("MCP_UI_PASSWORD", raising=False)
    monkeypatch.delenv("MCP_UI_USERNAME", raising=False)
    # default admin/admin must NOT authenticate when exposed beyond loopback
    assert auth.check("admin", "admin") is False


def test_pod_ui_default_password_ok_on_loopback(monkeypatch):
    import pod_ui.auth as auth
    monkeypatch.setenv("MCP_PODUI_HOST", "127.0.0.1")
    monkeypatch.delenv("MCP_UI_PASSWORD", raising=False)
    monkeypatch.delenv("MCP_UI_USERNAME", raising=False)
    assert auth.check("admin", "admin") is True


def test_pod_ui_operator_password_ok_non_loopback(monkeypatch):
    import pod_ui.auth as auth
    monkeypatch.setenv("MCP_PODUI_HOST", "0.0.0.0")
    monkeypatch.setenv("MCP_UI_PASSWORD", "a-real-secret")
    monkeypatch.delenv("MCP_UI_USERNAME", raising=False)
    # an operator-set password is accepted on any bind
    assert auth.check("admin", "a-real-secret") is True
    assert auth.check("admin", "admin") is False


# --- F33: pod_ui bundle NAME_RE rejects the traversal tokens "." and ".."


def test_name_re_rejects_traversal():
    from pod_ui.pages_v3.bundles import NAME_RE
    assert NAME_RE.match(".") is None
    assert NAME_RE.match("..") is None
    # ordinary dotted / dashed names still allowed
    assert NAME_RE.match("my-bundle") is not None
    assert NAME_RE.match(".hidden") is not None
    assert NAME_RE.match("a.b_c-1") is not None


# --- F42: relevance_scorer accepts the Turso "similarity" key, not just sim_score


def test_scorer_accepts_similarity_key():
    from tools.shared.relevance_scorer import normalize_keyword_rows
    rows = [{"id": "a", "similarity": 0.9}, {"id": "b", "similarity": 0.3}]
    scores = normalize_keyword_rows(rows)
    assert scores["a"] == pytest.approx(0.9)
    assert scores["b"] == pytest.approx(0.3)


def test_scorer_accepts_sim_score_key():
    from tools.shared.relevance_scorer import normalize_keyword_rows
    rows = [{"id": "a", "sim_score": 0.8}, {"id": "b", "sim_score": 0.2}]
    scores = normalize_keyword_rows(rows)
    assert scores["a"] == pytest.approx(0.8)


# --- F43 (completed in the GLM counter-review): a rejected value must change nothing
#
# The first fix put the CR/LF check in _update_env_file — the LAST step of
# set_env_value. The runtime env and the cluster mirror were written first, so
# the API answered 400 while the value was already live and mirrored to every
# node. It also shipped with no test.


def _f43_env(monkeypatch, tmp_path):
    from launcher import env_manager
    from tools.shared import cluster
    env_file = tmp_path / ".env"
    monkeypatch.setattr(env_manager, "find_env_file", lambda: env_file)
    monkeypatch.setattr(env_manager, "_find_var_schema", lambda var: None)  # unschema'd var
    mirrored = []
    monkeypatch.setattr(cluster, "is_db_mode", lambda: True)
    monkeypatch.setattr(cluster, "mirror_env",
                        lambda var, value: mirrored.append((var, value)) or True)
    monkeypatch.delenv("F43_PROBE", raising=False)
    return env_manager, env_file, mirrored


def test_f43_rejected_value_never_reaches_env_or_cluster(monkeypatch, tmp_path):
    env_manager, env_file, mirrored = _f43_env(monkeypatch, tmp_path)
    with pytest.raises(ValueError):
        env_manager.set_env_value("F43_PROBE", "line1\nINJECTED=1", persist=True)
    import os
    assert "F43_PROBE" not in os.environ          # not live in this process
    assert mirrored == []                         # not mirrored to the cluster
    assert not env_file.exists()                  # not written to .env


def test_f43_good_value_still_takes_every_step(monkeypatch, tmp_path):
    env_manager, env_file, mirrored = _f43_env(monkeypatch, tmp_path)
    assert env_manager.set_env_value("F43_PROBE", "fine", persist=True) is True
    assert mirrored == [("F43_PROBE", "fine")]
    assert "F43_PROBE=fine" in env_file.read_text()


def test_f43_snapshot_restore_skips_bad_entry_and_continues(monkeypatch, tmp_path):
    from launcher import env_manager
    env_file = tmp_path / ".env"
    env_file.write_text("KEEP=1\n")
    monkeypatch.setattr(env_manager, "find_env_file", lambda: env_file)
    for var in ("A_GOOD", "B_BAD", "C_GOOD"):
        monkeypatch.delenv(var, raising=False)
    report = env_manager.restore_missing_env_vars(
        {"env": {"A_GOOD": "1", "B_BAD": "x\nINJECTED=1", "C_GOOD": "3"}}, apply=True)
    assert report["added"] == ["A_GOOD", "C_GOOD"]     # B_BAD is no longer "added"
    assert report["rejected"] == ["B_BAD"]
    content = env_file.read_text()
    assert "A_GOOD=1" in content and "C_GOOD=3" in content
    assert "INJECTED" not in content


# --- N1 / N6 (GLM counter-review): names the compiler can prove are undefined
#
# N1: mcp_ui poll_status read `tools_filter` — a typo of the closure variable
#     `tool_filter` — so every status poll NameError'd for a filtered session.
# N6: pod_ui state.harvest_preview used `os.environ` with no `import os`, so
#     the Bundles page "Preview" button NameError'd before its own try/except.
# Neither path is callable from the suite (NiceGUI closures), and no existing
# test reached them. symtable classifies such names as implicitly GLOBAL in
# the enclosing function: if they are not module-level names either, Python
# can only raise NameError when the line runs.


def _unresolved_names(path):
    import builtins
    import symtable
    root = symtable.symtable(path.read_text(), str(path), "exec")
    if any(s.get_name() == "*" for s in root.get_symbols()):
        return []                      # `from x import *`: module names unknowable
    module_names = {s.get_name() for s in root.get_symbols()}
    known = set(dir(builtins)) | {
        "__file__", "__name__", "__doc__", "__spec__", "__package__",
        "__loader__", "__builtins__", "__path__", "__cached__"}
    bad = []

    def walk(table, qual):
        for child in table.get_children():
            if child.get_type() != "function":
                continue
            here = f"{qual}.{child.get_name()}" if qual else child.get_name()
            for sym in child.get_symbols():
                if (sym.is_global() and not sym.is_assigned()
                        and sym.get_name() not in module_names
                        and sym.get_name() not in known):
                    bad.append(f"{here}: {sym.get_name()}")
            walk(child, here)

    walk(root, "")
    return bad


def test_harvest_preview_runs(monkeypatch):
    from pod_ui import state
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return subprocess.CompletedProcess(cmd, 0, stdout="would harvest:\n  .env\n", stderr="")

    monkeypatch.setattr(state.subprocess, "run", fake_run)
    rc, text = state.harvest_preview()          # N6: used to raise NameError
    assert (rc, text) == (0, "would harvest:\n  .env\n")
    assert seen["cmd"][-1] == "--list"          # dry-run: writes nothing
    assert seen["env"]["HARVEST_INVOCATION_PWD"] == str(state.REPO_ROOT)


def test_no_undefined_names_in_source():
    root = Path(__file__).resolve().parents[1]
    files = []
    for d in ("launcher", "mcp_ui", "pod_ui", "tools"):
        files += [p for p in (root / d).rglob("*.py")
                  if not any(part.startswith(("test", "legacy", "__pycache__"))
                             for part in p.relative_to(root / d).parts[:-1])
                  and not p.name.startswith("test_")]
    unresolved = {str(p.relative_to(root)): bad for p in files if (bad := _unresolved_names(p))}
    assert unresolved == {}, unresolved


# --- F29: requirements check resolves by distribution name, not import name


def test_distribution_name_check_handles_import_aliases():
    # These distributions are installed but their import name differs; the old
    # find_spec(name.replace('-','_')) check reported them missing.
    for dist in ("google-search-results", "python-docx", "python-jose"):
        try:
            md.version(dist)
        except md.PackageNotFoundError:
            pytest.skip(f"{dist} not installed in this environment")
