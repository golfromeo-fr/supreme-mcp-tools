"""Entry-chain tests for scripts/startlauncher.sh.

The script ends in an ``exec``; these tests shim ``exec`` as a bash function
(which shadows the builtin) so the final command line is captured instead of
the launcher actually starting. No servers are touched.

- R6 (review 2026-11-11): the modern engine takes tools only via ``--tools``
  (comma-separated) — forwarding bare positional names used to die with
  argparse "unrecognized arguments".
- R10: ``--health-check-logs`` is only forwarded when explicitly given —
  the script's own default used to clobber the ``MCP_HEALTH_CHECK_LOGS``
  knob from .env (see test for the legacy default shape).
"""
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_script(args: list[str], extra_env: dict | None = None,
                stub_dir: Path | None = None) -> subprocess.CompletedProcess:
    """Run startlauncher.sh with ``exec`` captured; return the process result.

    ``exec`` is shadowed by an EXPORTED bash function — the script runs in its
    own nested bash, so a plain function definition would not survive, and the
    real launcher would boot (the timeout is a belt-and-braces guard against
    that ever happening again).

    The dependency-sync hook is skipped by default (STARTLAUNCHER_SKIP_DEPS=1)
    so argv-translation tests stay hermetic; the sync-hook tests pass an
    explicit env plus a stub python3 on PATH."""
    shim = (
        "exec() { printf '%s\\n' \"$*\"; }\n"
        "export -f exec\n"
        f"bash '{PROJECT_ROOT}/scripts/startlauncher.sh' "
        + " ".join(shlex.quote(a) for a in args)
        + "\n"
    )
    env = os.environ.copy()
    env["STARTLAUNCHER_SKIP_DEPS"] = "1"
    # Keep these tests independent of the checkout's ignored .env file.
    env["STARTLAUNCHER_TOOLS"] = "simplemcp ragmcp seekmcp memorymcp databasemcp convertermcp"
    if extra_env:
        env.update(extra_env)
    if stub_dir is not None:
        env["PATH"] = f"{stub_dir}:{env.get('PATH', '')}"
    return subprocess.run(
        ["bash", "-c", shim],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        env=env,
        timeout=30,
    )


def _captured_exec(args: list[str]) -> str:
    result = _run_script(args)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _stub_python3(stub_dir: Path, log_file: Path, sync_rc: int = 0) -> None:
    """Fake python3: records the sync call; everything else (incl. common.sh's
    dotenv heredoc) passes through to the real python3."""
    real = shutil.which("python3")
    assert real, "python3 not on PATH"
    script = stub_dir / "python3"
    script.write_text(
        "#!/usr/bin/env bash\n"
        'for a in "$@"; do\n'
        '  case "$a" in\n'
        '    */requirements_manager.py)\n'
        f'      echo sync >> {shlex.quote(str(log_file))}\n'
        f'      exit {sync_rc} ;;\n'
        "  esac\n"
        "done\n"
        f'exec "{real}" "$@"\n'
    )
    script.chmod(0o755)


def test_modern_tools_translated_to_flag():
    """R6: -t seekmcp memorymcp under --engine modern becomes --tools a,b."""
    line = _captured_exec(["--engine", "modern", "-t", "seekmcp memorymcp"])
    assert line.split() == ["python3", "-m", "launcher", "--tools", "seekmcp,memorymcp"]


def test_modern_comma_form_normalized():
    """R6: the comma form is accepted and travels as a single --tools value."""
    line = _captured_exec(["--engine", "modern", "--tools=seekmcp,memorymcp"])
    assert "--tools seekmcp,memorymcp" in line


def test_modern_all_forwards_no_tools_filter():
    """--all under modern means "all discovered": no --tools on the line."""
    line = _captured_exec(["--engine", "modern", "--all"])
    assert line.split() == ["python3", "-m", "launcher"]


def test_modern_default_tools_reach_the_engine():
    """The default 6-tool list used to kill the modern engine on argv."""
    line = _captured_exec(["--engine", "modern"])
    assert line.endswith("--tools simplemcp,ragmcp,seekmcp,memorymcp,databasemcp,convertermcp")


def test_legacy_keeps_positional_forwarding():
    """The legacy engine's historical positional shape is untouched — and the
    script's flags are PREPENDED: argparse can't parse positionals that follow
    optionals, so a forwarded bare word before --health-check-logs used to die
    with "unrecognized arguments"."""
    line = _captured_exec(["-t", "seekmcp", "memorymcp"])
    parts = line.split()
    assert parts[0] == str(PROJECT_ROOT / "launchmcp.py")
    # flags come before the positionals, both tools survive
    assert "--health-check-logs" in parts and parts.index("--health-check-logs") < 3
    assert parts[-2:] == ["memorymcp", "seekmcp"]


# --- dependency sync hook (requirements_manager.py sync) --------------------


def test_sync_hook_runs_before_exec_when_enabled(tmp_path):
    """Default (no --skip-deps, not in a container): sync runs before exec."""
    log = tmp_path / "sync.log"
    _stub_python3(tmp_path, log)
    res = _run_script(
        ["-t", "seekmcp"],
        extra_env={"STARTLAUNCHER_SKIP_DEPS": "0"},
        stub_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    assert log.read_text().strip() == "sync"
    assert str(PROJECT_ROOT / "launchmcp.py") in res.stdout


def test_skip_deps_flag_bypasses_sync(tmp_path):
    log = tmp_path / "sync.log"
    _stub_python3(tmp_path, log)
    res = _run_script(
        ["--skip-deps", "-t", "seekmcp"],
        extra_env={"STARTLAUNCHER_SKIP_DEPS": "0"},
        stub_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    assert not log.exists()
    assert str(PROJECT_ROOT / "launchmcp.py") in res.stdout


def test_skip_deps_env_bypasses_sync(tmp_path):
    log = tmp_path / "sync.log"
    _stub_python3(tmp_path, log)
    res = _run_script(
        ["-t", "seekmcp"],
        extra_env={"STARTLAUNCHER_SKIP_DEPS": "1"},
        stub_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    assert not log.exists()


def test_sync_failure_warns_and_launches_anyway(tmp_path):
    """A failed sync is soft: warning on stderr, launcher still exec'd."""
    log = tmp_path / "sync.log"
    _stub_python3(tmp_path, log, sync_rc=1)
    res = _run_script(
        ["-t", "seekmcp"],
        extra_env={"STARTLAUNCHER_SKIP_DEPS": "0"},
        stub_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    assert log.read_text().strip() == "sync"
    assert "WARNING: dependency sync failed" in res.stderr
    assert str(PROJECT_ROOT / "launchmcp.py") in res.stdout


@pytest.mark.parametrize("flag", ["--dry-run", "--list-tools"])
def test_preview_flags_skip_sync(tmp_path, flag):
    """Preview invocations are read-only: no dependency mutation."""
    log = tmp_path / "sync.log"
    _stub_python3(tmp_path, log)
    res = _run_script(
        [flag, "seekmcp"],
        extra_env={"STARTLAUNCHER_SKIP_DEPS": "0"},
        stub_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    assert not log.exists()
    assert flag in res.stdout


# --- Python version bootstrap (MIN_PYTHON in requirements_manager.py) --------


def _make_temp_project(tmp_path: Path, min_python: str) -> Path:
    """Minimal copy of scripts + requirements_manager with a chosen MIN_PYTHON."""
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    shutil.copy(PROJECT_ROOT / "scripts" / "common.sh", proj / "scripts" / "common.sh")
    shutil.copy(PROJECT_ROOT / "scripts" / "startlauncher.sh", proj / "scripts" / "startlauncher.sh")
    text = (PROJECT_ROOT / "requirements_manager.py").read_text()
    assert "MIN_PYTHON = (3, 11)" in text
    text = text.replace("MIN_PYTHON = (3, 11)", f"MIN_PYTHON = ({min_python})", 1)
    (proj / "requirements_manager.py").write_text(text)
    return proj


def _stub_python_scripts(stub_dir: Path, with_candidate: bool = True) -> None:
    """python3 pretends to be too old; python3.16 passes version checks and
    'creates a venv' by symlinking real python3 as .venv/bin/python3."""
    real = shutil.which("python3")
    assert real
    old = stub_dir / "python3"
    old.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "-c" ]; then exit 1; fi\n'
        f"exec {shlex.quote(real)} \"$@\"\n"
    )
    old.chmod(0o755)
    if not with_candidate:
        return
    cand = stub_dir / "python3.16"
    cand.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "-c" ]; then exit 0; fi\n'
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        '  mkdir -p "$3/bin"\n'
        f'  ln -s {shlex.quote(real)} "$3/bin/python3"\n'
        "  exit 0\n"
        "fi\n"
        "exit 1\n"
    )
    cand.chmod(0o755)


def _run_temp_launcher(proj: Path, args: list[str], stub_dir: Path) -> subprocess.CompletedProcess:
    shim = (
        "exec() { printf '%s\\n' \"$*\"; }\n"
        "export -f exec\n"
        f"bash '{proj}/scripts/startlauncher.sh' "
        + " ".join(shlex.quote(a) for a in args)
        + "\n"
    )
    env = os.environ.copy()
    env["PATH"] = f"{stub_dir}:/usr/bin:/bin"
    env.pop("STARTLAUNCHER_SKIP_DEPS", None)
    return subprocess.run(["bash", "-c", shim], capture_output=True, text=True,
                          cwd=proj, env=env, timeout=30)


def test_startlauncher_creates_venv_when_python_too_old(tmp_path):
    real = shutil.which("python3")
    proj = _make_temp_project(tmp_path, "3, 12")
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    _stub_python_scripts(stub_dir)
    res = _run_temp_launcher(proj, ["--skip-deps", "-t", "seekmcp"], stub_dir)
    assert res.returncode == 0, res.stderr
    assert "Python 3.12+ required" in res.stderr
    assert "creating" in res.stderr and "python3.16" in res.stderr
    assert (proj / ".venv" / "bin" / "python3").exists()
    assert str(proj / "launchmcp.py") in res.stdout  # exec line reached
    assert real  # sanity


def test_startlauncher_errors_when_python_too_old_and_no_candidate(tmp_path):
    proj = _make_temp_project(tmp_path, "99, 99")
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    _stub_python_scripts(stub_dir, with_candidate=False)
    res = _run_temp_launcher(proj, ["--skip-deps", "-t", "seekmcp"], stub_dir)
    assert res.returncode == 1
    assert "Python 99.99+ required" in res.stderr
    assert "no newer python3 found" in res.stderr
    assert not (proj / ".venv").exists()


def _python_with_dotenv() -> Path:
    candidates = [PROJECT_ROOT / ".venv" / "bin" / "python3", Path(sys.executable)]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        if not (candidate.parent.parent / "pyvenv.cfg").is_file():
            continue
        check = subprocess.run(
            [str(candidate), "-c", "from dotenv import dotenv_values"],
            capture_output=True,
            text=True,
        )
        if check.returncode == 0:
            return candidate
    pytest.skip("test requires a Python interpreter with the project python-dotenv dependency")


def test_smc_env_export_without_env_file_does_not_probe_python(tmp_path):
    """A bare checkout needs no dotenv installation when it has no .env."""
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    shutil.copy(PROJECT_ROOT / "scripts" / "common.sh", proj / "scripts" / "common.sh")
    system_bin = tmp_path / "system-bin"
    system_bin.mkdir()
    probe_log = tmp_path / "python-probed"
    system_python = system_bin / "python3"
    system_python.write_text(
        "#!/usr/bin/env bash\n"
        f"echo probed >> {shlex.quote(str(probe_log))}\n"
        "exit 1\n"
    )
    system_python.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{system_bin}:/usr/bin:/bin"
    env.pop("VIRTUAL_ENV", None)
    res = subprocess.run(
        ["bash", "-c", f'. "{proj}/scripts/common.sh"; smc_env_export STARTLAUNCHER_TOOLS'],
        capture_output=True,
        text=True,
        cwd=proj,
        env=env,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout == ""
    assert not probe_log.exists()


def test_startlauncher_reads_dotenv_with_repo_venv_before_python_bootstrap(tmp_path):
    """The system Python may lack dotenv even when the repo venv is ready."""
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    shutil.copy(PROJECT_ROOT / "scripts" / "common.sh", proj / "scripts" / "common.sh")
    shutil.copy(PROJECT_ROOT / "scripts" / "startlauncher.sh", proj / "scripts" / "startlauncher.sh")
    (proj / "requirements_manager.py").write_text("MIN_PYTHON = (3, 0)\n")
    (proj / ".env").write_text("STARTLAUNCHER_TOOLS=simplemcp,databasemcp,seekmcp\n")
    dotenv_python = _python_with_dotenv()
    (proj / ".venv").symlink_to(dotenv_python.parent.parent, target_is_directory=True)

    # Mimic a system python3 without python-dotenv. The repo venv must win for
    # .env parsing, while the stub still satisfies the later version probe.
    system_bin = tmp_path / "system-bin"
    system_bin.mkdir()
    system_python = system_bin / "python3"
    system_python.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "${1-}" = "-c" ]; then\n'
        '  case "${2-}" in *dotenv*) exit 1 ;; *) exit 0 ;; esac\n'
        "fi\n"
        "exit 1\n"
    )
    system_python.chmod(0o755)

    shim = (
        "exec() { printf '%s\\n' \"$*\"; }\n"
        "export -f exec\n"
        f"bash '{proj}/scripts/startlauncher.sh' --skip-deps\n"
    )
    env = os.environ.copy()
    env["PATH"] = f"{system_bin}:/usr/bin:/bin"
    env.pop("VIRTUAL_ENV", None)
    for key in ("STARTLAUNCHER_TOOLS", "STARTLAUNCHER_ENGINE", "STARTLAUNCHER_SKIP_DEPS"):
        env.pop(key, None)
    res = subprocess.run(
        ["bash", "-c", shim], capture_output=True, text=True, cwd=proj, env=env, timeout=30
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().split()[-3:] == ["simplemcp", "databasemcp", "seekmcp"]


def test_startlauncher_reads_dotenv_from_active_venv(tmp_path):
    """An exported VIRTUAL_ENV (e.g. /workspaces/python_env) wins over system Python."""
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    shutil.copy(PROJECT_ROOT / "scripts" / "common.sh", proj / "scripts" / "common.sh")
    shutil.copy(PROJECT_ROOT / "scripts" / "startlauncher.sh", proj / "scripts" / "startlauncher.sh")
    (proj / "requirements_manager.py").write_text("MIN_PYTHON = (3, 0)\n")
    (proj / ".env").write_text("STARTLAUNCHER_TOOLS=simplemcp,databasemcp,seekmcp\n")
    active_venv = tmp_path / "python_env"
    active_venv.symlink_to(_python_with_dotenv().parent.parent, target_is_directory=True)

    system_bin = tmp_path / "system-bin"
    system_bin.mkdir()
    system_python = system_bin / "python3"
    system_python.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "${1-}" = "-c" ]; then\n'
        '  case "${2-}" in *dotenv*) exit 1 ;; *) exit 0 ;; esac\n'
        "fi\n"
        "exit 1\n"
    )
    system_python.chmod(0o755)

    shim = (
        "exec() { printf '%s\\n' \"$*\"; }\n"
        "export -f exec\n"
        f"bash '{proj}/scripts/startlauncher.sh' --skip-deps\n"
    )
    env = os.environ.copy()
    env["PATH"] = f"{system_bin}:/usr/bin:/bin"
    env["VIRTUAL_ENV"] = str(active_venv)
    for key in ("STARTLAUNCHER_TOOLS", "STARTLAUNCHER_ENGINE", "STARTLAUNCHER_SKIP_DEPS"):
        env.pop(key, None)
    res = subprocess.run(
        ["bash", "-c", shim], capture_output=True, text=True, cwd=proj, env=env, timeout=30
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().split()[-3:] == ["simplemcp", "databasemcp", "seekmcp"]


def test_startlauncher_fails_loudly_if_dotenv_unavailable(tmp_path):
    """Do not silently ignore .env and launch the built-in default tool set."""
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    shutil.copy(PROJECT_ROOT / "scripts" / "common.sh", proj / "scripts" / "common.sh")
    shutil.copy(PROJECT_ROOT / "scripts" / "startlauncher.sh", proj / "scripts" / "startlauncher.sh")
    (proj / ".env").write_text("STARTLAUNCHER_TOOLS=simplemcp,databasemcp,seekmcp\n")
    system_bin = tmp_path / "system-bin"
    system_bin.mkdir()
    system_python = system_bin / "python3"
    system_python.write_text("#!/usr/bin/env bash\nexit 1\n")
    system_python.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{system_bin}:/usr/bin:/bin"
    env.pop("VIRTUAL_ENV", None)
    env.pop("STARTLAUNCHER_TOOLS", None)
    res = subprocess.run(
        ["bash", str(proj / "scripts" / "startlauncher.sh"), "--skip-deps", "-t", "seekmcp"],
        capture_output=True,
        text=True,
        cwd=proj,
        env=env,
        timeout=30,
    )
    assert res.returncode != 0
    assert "python-dotenv is unavailable" in res.stderr
    assert "could not load .env" in res.stderr
