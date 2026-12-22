"""Manifest-fingerprint dependency sync (requirements_manager.py sync).

Covers the state/decision machinery in isolation with a temp project root and
a stubbed subprocess.run — no pip, no network:

- fingerprint covers relative paths + manifest bytes (content change, added
  manifest, removed manifest all flip it)
- matching state + interpreter is a no-op (subprocess never called) that
  still logs a one-line [deps] status
- changed state / missing state / corrupt state / interpreter change / --force
  runs pip: first a best-effort pip self-upgrade, then the manifest install
- installs every manifest in ONE pip invocation (CPU-safe: ragmcp's
  --extra-index-url must apply to the same resolution as torch)
- failure leaves state untouched so the next run retries; interpreter change
  invalidates
"""
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requirements_manager as rm


def _write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def _assert_sync_calls(calls) -> list[str]:
    """One pip self-upgrade call followed by one all-manifests install call."""
    assert len(calls) == 2, calls
    (up_cmd, _), (inst_cmd, _) = calls
    assert up_cmd[:5] == [sys.executable, "-m", "pip", "install", "--quiet"]
    assert up_cmd[-2:] == ["--upgrade", "pip"]
    assert "--upgrade" not in inst_cmd
    return inst_cmd


@pytest.fixture()
def project(tmp_path):
    root = tmp_path / "proj"
    _write(root, "requirements.txt", "mcp==2.3.0\nfastmcp==4.2.10\n")
    _write(root, "tools/ragmcp/requirements.txt",
           "--extra-index-url https://download.pytorch.org/whl/cpu\n"
           "torch>=2.16.0\n")
    return root


@pytest.fixture()
def calls(monkeypatch):
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(rm, "subprocess", types.SimpleNamespace(run=fake_run))
    return seen


def test_find_requirements_finds_nested_and_skips_excluded_dirs(project):
    _write(project, ".git/requirements.txt", "evil==1\n")
    _write(project, ".venv/requirements.txt", "evil==1\n")
    _write(project, "tools/x/requirements.txt", "x==1\n")
    rels = [p.relative_to(project).as_posix() for p in rm.find_requirements(project)]
    assert rels == ["requirements.txt", "tools/ragmcp/requirements.txt", "tools/x/requirements.txt"]


def test_fingerprint_changes_on_content_add_and_remove(project):
    fp0 = rm.compute_fingerprint(project)
    _write(project, "requirements.txt", "mcp==2.3.0\nfastmcp==4.2.10\n# edit\n")
    fp_content = rm.compute_fingerprint(project)
    assert fp_content != fp0

    _write(project, "tools/convertermcp/requirements.txt", "python-docx>=1.1.0\n")
    fp_added = rm.compute_fingerprint(project)
    assert fp_added != fp_content

    (project / "tools/convertermcp/requirements.txt").unlink()
    assert rm.compute_fingerprint(project) == fp_content


def test_first_sync_upgrades_pip_then_installs_all_manifests_in_one_call(project, calls, capsys):
    rc = rm.sync_requirements(project)
    assert rc == 0
    out = capsys.readouterr().out
    assert "[deps] ╭─ Dependency check " in out
    assert "SYNCING — manifests or interpreter changed" in out
    assert "pip: " in out
    assert "✓ SYNCED — 2 manifests (3 packages) in " in out
    assert "interpreter: Python " in out
    assert "[deps] ╰" in out
    cmd = _assert_sync_calls(calls)
    assert cmd[:4] == [sys.executable, "-m", "pip", "install"]
    assert "--quiet" in cmd
    r_flags = [(cmd[i], cmd[i + 1]) for i in range(len(cmd) - 1) if cmd[i] == "-r"]
    assert [Path(p) for _, p in r_flags] == rm.find_requirements(project)
    # single call carries both manifests — the CPU-index line must ride with torch
    assert len(r_flags) == 2
    state = json.loads((project / rm.STATE_FILE).read_text())
    assert state["fingerprint"] == rm.compute_fingerprint(project)
    assert state["interpreter"] == rm._interpreter_info()
    assert state["manifests"] == [
        "requirements.txt", "tools/ragmcp/requirements.txt"]


def test_second_sync_is_noop_and_logs_status(project, calls, capsys):
    assert rm.sync_requirements(project) == 0
    calls.clear()
    capsys.readouterr()
    assert rm.sync_requirements(project) == 0
    assert calls == []
    out = capsys.readouterr()
    assert "[deps] ╭─ Dependency check " in out.out
    assert "✓ UP TO DATE — 2 manifests (3 packages) unchanged · fingerprint " in out.out
    assert "interpreter: Python " in out.out
    assert "last synced: " in out.out
    assert "[deps] ╰" in out.out
    assert out.err == ""


def test_manifest_content_change_retriggers_sync(project, calls):
    rm.sync_requirements(project)
    calls.clear()
    _write(project, "tools/ragmcp/requirements.txt",
           "--extra-index-url https://download.pytorch.org/whl/cpu\ntorch>=2.16.1\n")
    assert rm.sync_requirements(project) == 0
    _assert_sync_calls(calls)
    assert json.loads((project / rm.STATE_FILE).read_text())["fingerprint"] == rm.compute_fingerprint(project)


def test_added_manifest_retriggers_sync(project, calls):
    rm.sync_requirements(project)
    calls.clear()
    _write(project, "tools/new/requirements.txt", "foo>=1\n")
    assert rm.sync_requirements(project) == 0
    _assert_sync_calls(calls)


def test_interpreter_change_retriggers_sync(project, calls, monkeypatch):
    rm.sync_requirements(project)
    calls.clear()
    state = json.loads((project / rm.STATE_FILE).read_text())
    state["interpreter"] = dict(state["interpreter"], executable="/other/python")
    (project / rm.STATE_FILE).write_text(json.dumps(state))
    assert rm.sync_requirements(project) == 0
    _assert_sync_calls(calls)


def test_force_reruns_even_when_state_matches(project, calls):
    rm.sync_requirements(project)
    calls.clear()
    assert rm.sync_requirements(project, force=True) == 0
    _assert_sync_calls(calls)


def test_corrupt_state_triggers_sync(project, calls):
    (project / rm.STATE_FILE).write_text("{not json")
    assert rm.sync_requirements(project) == 0
    _assert_sync_calls(calls)


def test_failed_install_does_not_write_state_and_retries(project, monkeypatch):
    seen = []

    def failing(cmd, **kwargs):
        seen.append(cmd)
        rc = 2 if "-r" in cmd else 0  # pip upgrade ok, manifest install fails
        return subprocess.CompletedProcess(cmd, rc)

    monkeypatch.setattr(rm, "subprocess", types.SimpleNamespace(run=failing))
    assert rm.sync_requirements(project) == 2
    assert len(seen) == 2  # pip upgrade, then failing manifest install
    assert not (project / rm.STATE_FILE).exists()

    monkeypatch.setattr(
        rm, "subprocess",
        types.SimpleNamespace(
            run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0)))
    assert rm.sync_requirements(project) == 0
    assert (project / rm.STATE_FILE).exists()


def test_pip_upgrade_success_is_reported(project, calls, capsys, monkeypatch):
    versions = iter(["26.1.2", "26.3.1"])
    monkeypatch.setattr(rm, "_pip_version", lambda: next(versions))
    assert rm.sync_requirements(project) == 0
    out = capsys.readouterr().out
    assert "pip: 26.1.2 -> 26.3.1" in out


def test_unchanged_pip_is_reported(project, calls, capsys, monkeypatch):
    monkeypatch.setattr(rm, "_pip_version", lambda: "26.3.1")
    assert rm.sync_requirements(project) == 0
    out = capsys.readouterr().out
    assert "pip: 26.3.1 (already current)" in out


def test_pip_upgrade_failure_is_soft_and_install_continues(project, monkeypatch, capsys):
    seen = []

    def mixed(cmd, **kwargs):
        seen.append(cmd)
        rc = 1 if "--upgrade" in cmd else 0
        return subprocess.CompletedProcess(cmd, rc)

    monkeypatch.setattr(rm, "subprocess", types.SimpleNamespace(run=mixed))
    monkeypatch.setattr(rm, "_pip_version", lambda: "26.1.2")
    assert rm.sync_requirements(project) == 0
    out = capsys.readouterr().out
    assert "pip: upgrade failed (pip exited 1) — continuing with 26.1.2" in out
    assert len(seen) == 2
    state = json.loads((project / rm.STATE_FILE).read_text())
    assert state["fingerprint"] == rm.compute_fingerprint(project)


def test_verbose_includes_full_pip_output(project, calls):
    assert rm.sync_requirements(project, verbose=True) == 0
    assert len(calls) == 2
    assert all("--quiet" not in c[0] for c in calls)


def test_state_file_is_gitignored():
    ignore = (PROJECT_ROOT / ".gitignore").read_text()
    for name in (".deps_state.json", ".deps_state.json.tmp", ".deps_state.lock"):
        assert name in ignore, name


def test_colorize_only_on_tty_and_respects_no_color(monkeypatch):
    tty = types.SimpleNamespace(isatty=lambda: True)
    pipe = types.SimpleNamespace(isatty=lambda: False)
    assert "\033[" in rm._colorize("x", "green", stream=tty)
    assert rm._colorize("x", "green", stream=pipe) == "x"
    monkeypatch.setenv("NO_COLOR", "1")
    assert rm._colorize("x", "green", stream=tty) == "x"


def test_sync_rejects_python_below_minimum(project, calls, capsys, monkeypatch):
    monkeypatch.setattr(rm, "python_version_ok", lambda: False)
    assert rm.sync_requirements(project) == 1
    assert calls == []
    captured = capsys.readouterr()
    assert "PYTHON TOO OLD" in captured.err
    assert "PYTHON" in captured.err
    assert not (project / rm.STATE_FILE).exists()