#!/usr/bin/env python3
"""
requirements_manager.py — Manage all requirements.txt files across the project.

Usage:
    python requirements_manager.py                  # Show status overview
    python requirements_manager.py install          # Install all requirements
    python requirements_manager.py sync             # Install only if manifests changed
    python requirements_manager.py merge            # Merge all into one file
    python requirements_manager.py check            # Check which packages are missing
    python requirements_manager.py list             # List all unique packages
    python requirements_manager.py freeze           # Show installed vs required versions
    python requirements_manager.py outdated         # Check for outdated packages
"""

import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
import re
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent

SKIP_DIRS = {".git", ".kilo", "old", "__pycache__", ".venv", "env", "node_modules"}

# Manifest-fingerprint sync state (gitignored, per checkout + interpreter).
STATE_FILE = ".deps_state.json"
STATE_LOCK_FILE = ".deps_state.lock"

# Minimum Python for this repository. fastmcp 4.2 / nicegui 4.2 / torch 2.16
# require >=3.11. startlauncher.sh reads this literal (`MIN_PYTHON = (X, Y)`)
# and auto-selects/creates a newer .venv when the active python3 is too old;
# keep the assignment line sed-friendly and bump it when a floor requires it.
MIN_PYTHON = (3, 11)


def python_version_ok() -> bool:
    """True when the running interpreter satisfies MIN_PYTHON."""
    return sys.version_info[:2] >= MIN_PYTHON


def find_requirements(root: Path | None = None) -> list[Path]:
    root = root or PROJECT_ROOT
    results = []
    for p in sorted(root.rglob("requirements.txt")):
        parts = set(p.relative_to(root).parts)
        if parts & SKIP_DIRS:
            continue
        results.append(p)
    return results


def parse_requirements(path: Path) -> list[dict]:
    entries = []
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("--") or stripped.startswith("-r ") or stripped.startswith("-c "):
            entries.append({"raw": stripped, "type": "flag"})
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*(.*)?$", stripped)
        if m:
            entries.append({"name": m.group(1).lower(), "specifier": (m.group(2) or "").strip(), "raw": stripped, "type": "package"})
        else:
            entries.append({"raw": stripped, "type": "raw"})
    return entries


def cmd_status():
    reqs = find_requirements()
    print(f"Found {len(reqs)} requirements.txt files:\n")
    for path in reqs:
        rel = path.relative_to(PROJECT_ROOT)
        entries = parse_requirements(path)
        pkgs = [e for e in entries if e["type"] == "package"]
        flags = [e for e in entries if e["type"] == "flag"]
        print(f"  {rel}")
        print(f"    {len(pkgs)} packages, {len(flags)} pip flags")
    print()


def compute_fingerprint(root: Path | None = None) -> str:
    """sha256 over every manifest's relative path + bytes (content-addressed)."""
    root = root or PROJECT_ROOT
    h = hashlib.sha256()
    for path in find_requirements(root):
        h.update(path.relative_to(root).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _interpreter_info() -> dict:
    return {
        "executable": sys.executable,
        "prefix": sys.prefix,
        "python": platform.python_version(),
    }


def _load_state(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _state_matches(state: dict | None, fingerprint: str) -> bool:
    if not state:
        return False
    return (
        state.get("fingerprint") == fingerprint
        and state.get("interpreter") == _interpreter_info()
    )


def _write_state(root: Path, fingerprint: str, manifests: list[str]) -> dict:
    state = {
        "fingerprint": fingerprint,
        "interpreter": _interpreter_info(),
        "manifests": manifests,
        "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp = root / (STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(root / STATE_FILE)
    return state


@contextlib.contextmanager
def _sync_lock(root: Path):
    """Serialize concurrent syncs (two startlaunchers at once); POSIX flock."""
    try:
        handle = open(root / STATE_LOCK_FILE, "a+")
    except OSError:
        yield
        return
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:
            pass
        handle.close()


def _install_all(root: Path, verbose: bool = False) -> subprocess.CompletedProcess:
    """Install every manifest in ONE pip resolution.

    A single invocation matters for the CPU-torch contract: the
    --extra-index-url in tools/ragmcp/requirements.txt only applies to the
    resolution that reads it, so per-file pip calls (the old install loop)
    resolved torch from PyPI (CUDA wheels) before that file was reached. One
    ``pip install -r root -r tools/...`` call resolves torch to the +cpu wheel.
    """
    cmd = [sys.executable, "-m", "pip", "install"]
    if not verbose:
        cmd.append("--quiet")
    for path in find_requirements(root):
        cmd.extend(["-r", str(path)])
    return subprocess.run(cmd, cwd=str(root))


def _upgrade_pip(root: Path, verbose: bool = False) -> subprocess.CompletedProcess:
    """Upgrade pip itself in the active interpreter (part of every sync run)."""
    cmd = [sys.executable, "-m", "pip", "install"]
    if not verbose:
        cmd.append("--quiet")
    cmd.extend(["--upgrade", "pip"])
    return subprocess.run(cmd, cwd=str(root))


def _pip_version() -> str | None:
    import importlib.metadata as md

    try:
        return md.version("pip")
    except Exception:
        return None


def _warn_if_cuda_torch() -> None:
    """Warn when torch is a non-CPU build (the repo contract is CPU-only)."""
    import importlib.metadata as md

    try:
        version = md.version("torch")
    except md.PackageNotFoundError:
        return
    if "+cpu" in version:
        return
    print(
        f"WARNING: torch {version} is not a CPU build; reinstall the CPU wheel: "
        f"{sys.executable} -m pip install --force-reinstall torch "
        "--index-url https://download.pytorch.org/whl/cpu",
        file=sys.stderr,
    )


_ANSI = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "cyan": "\033[36m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "red": "\033[31m",
}
_BOX_WIDTH = 64


def _colorize(text: str, *styles: str, stream=None) -> str:
    """ANSI-colored text only on an interactive TTY (NO_COLOR respected)."""
    stream = stream or sys.stdout
    if os.environ.get("NO_COLOR") or not getattr(stream, "isatty", lambda: False)():
        return text
    return "".join(_ANSI[s] for s in styles) + text + _ANSI["reset"]


def _deps_print(text: str, *styles: str, stream=None) -> None:
    stream = stream or sys.stdout
    print(_colorize(text, *styles, stream=stream), file=stream, flush=True)


def _deps_header(stream=None) -> None:
    title = "Dependency check"
    dashes = _BOX_WIDTH - len(f"╭─ {title} ")
    _deps_print(f"[deps] ╭─ {title} " + "─" * dashes, "cyan", "bold", stream=stream)


def _deps_line(text: str, *styles: str, stream=None) -> None:
    _deps_print(f"[deps] │ {text}", *styles, stream=stream)


def _deps_footer(stream=None) -> None:
    _deps_print(f"[deps] ╰" + "─" * (_BOX_WIDTH - 1), "cyan", stream=stream)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _distinct_package_count(reqs: list[Path]) -> int:
    names = set()
    for path in reqs:
        for entry in parse_requirements(path):
            if entry["type"] == "package":
                names.add(entry["name"])
    return len(names)


def _fmt_synced_at(raw: str | None) -> str:
    if not raw:
        return "never"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return raw


def _interpreter_label() -> str:
    info = _interpreter_info()
    return f"Python {info['python']} at {info['executable']}"


def sync_requirements(root: Path | None = None, force: bool = False,
                      verbose: bool = False) -> int:
    """Install dependencies only when the manifests (or interpreter) changed.

    The fingerprint covers the contents + relative paths of every manifest
    found by find_requirements() plus the active interpreter. The state file
    is written only after a successful install, so a failed sync retries on
    the next run. A matching state is a no-op (no pip call, no network) that
    still prints a status block so the check is visible in startlauncher's
    early output. On an actual sync, pip itself is upgraded first
    (best-effort), then all manifests are installed in one CPU-safe call.
    Returns the exit code (0 = ok).
    """
    root = root or PROJECT_ROOT
    if not python_version_ok():
        _deps_header(stream=sys.stderr)
        _deps_line(
            f"✗ PYTHON TOO OLD — requires Python "
            f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}+, found {platform.python_version()} "
            f"({sys.executable})",
            "red", "bold", stream=sys.stderr)
        _deps_line("  run ./startlauncher (auto-selects/creates a newer .venv "
                   "when available) or activate a newer Python venv",
                   "dim", stream=sys.stderr)
        _deps_footer(stream=sys.stderr)
        return 1
    reqs = find_requirements(root)
    state_path = root / STATE_FILE
    with _sync_lock(root):
        fingerprint = compute_fingerprint(root)
        state = _load_state(state_path)
        matched = _state_matches(state, fingerprint)
        counts = (f"{_count(len(reqs), 'manifest')} "
                  f"({_count(_distinct_package_count(reqs), 'package')})")
        fp_short = fingerprint[:8]
        if not force and matched:
            _deps_header()
            _deps_line(f"✓ UP TO DATE — {counts} unchanged · fingerprint {fp_short}",
                       "green", "bold")
            _deps_line(f"  interpreter: {_interpreter_label()}", "dim")
            _deps_line(f"  last synced: {_fmt_synced_at(state.get('synced_at'))}",
                       "dim")
            _deps_footer()
            return 0
        reason = "forced reinstall" if matched else "manifests or interpreter changed"
        _deps_header()
        _deps_line(f"⟳ SYNCING — {reason} · {counts} · fingerprint {fp_short}",
                   "yellow", "bold")
        _deps_line(f"  interpreter: {_interpreter_label()}", "dim")
        started = time.monotonic()
        pip_before = _pip_version()
        pip_result = _upgrade_pip(root, verbose=verbose)
        pip_after = _pip_version()
        if pip_result.returncode != 0:
            _deps_line(
                f"  pip: upgrade failed (pip exited {pip_result.returncode}) — "
                f"continuing with {pip_after or 'unknown'}",
                "yellow")
        elif pip_before and pip_after and pip_before != pip_after:
            _deps_line(f"  pip: {pip_before} -> {pip_after}", "dim")
        else:
            _deps_line(f"  pip: {pip_after or 'unknown'} (already current)", "dim")
        result = _install_all(root, verbose=verbose)
        if result.returncode != 0:
            _deps_line(f"✗ SYNC FAILED — pip exited {result.returncode}; state not updated",
                       "red", "bold", stream=sys.stderr)
            _deps_line("  retry: python3 requirements_manager.py sync --force",
                       "dim", stream=sys.stderr)
            _deps_footer(stream=sys.stderr)
            return result.returncode or 1
        _write_state(root, fingerprint, [p.relative_to(root).as_posix() for p in reqs])
        _warn_if_cuda_torch()
        elapsed = time.monotonic() - started
        _deps_line(f"✓ SYNCED — {counts} in {elapsed:.1f}s · fingerprint {fp_short}",
                   "green", "bold")
        _deps_footer()
        return 0


def cmd_install():
    """Install all manifests in one CPU-safe resolution (always runs pip)."""
    rc = sync_requirements(PROJECT_ROOT, force=True)
    if rc:
        sys.exit(rc)


def cmd_sync(force: bool = False, verbose: bool = False):
    """Install only if the manifests / interpreter changed since last sync."""
    rc = sync_requirements(PROJECT_ROOT, force=force, verbose=verbose)
    if rc:
        sys.exit(rc)


def cmd_merge():
    reqs = find_requirements()
    seen = {}
    for path in reqs:
        rel = path.relative_to(PROJECT_ROOT)
        for e in parse_requirements(path):
            if e["type"] != "package":
                continue
            name = e["name"]
            spec = e["specifier"]
            seen.setdefault(name, {"specs": [], "sources": []})
            seen[name]["sources"].append(str(rel))
            if spec and spec not in seen[name]["specs"]:
                seen[name]["specs"].append(spec)

    lines = [
        "# Merged requirements from all tools",
        "# Generated by: python requirements_manager.py merge",
        "#",
    ]
    conflicts = []
    for name in sorted(seen.keys()):
        info = seen[name]
        specs = info["specs"]
        if not specs:
            spec = ""
        elif len(specs) == 1:
            spec = specs[0]
        else:
            # F08 (review 2026-12-03): the old merge was first-write-wins and
            # silently discarded a stricter spec from another file. Prefer an
            # exact pin (==) over a range, and surface the conflict loudly so a
            # stale/looser merged file is never written without a warning.
            exact = [s for s in specs if s.startswith("==")]
            spec = exact[0] if exact else specs[0]
            conflicts.append(f"{name}: {specs} -> chose {spec!r}")
        sources = ", ".join(sorted(set(info["sources"])))
        lines.append(f"{'#':<4}{name} ({sources})")
        lines.append(f"{name}{spec}" if spec else name)
    lines.append("")

    out = PROJECT_ROOT / "requirements.merged.txt"
    out.write_text("\n".join(lines))
    print(f"Wrote {len(seen)} packages to {out.relative_to(PROJECT_ROOT)}")
    if conflicts:
        print("WARNING: conflicting specs resolved (exact pin preferred):")
        for c in conflicts:
            print(f"  {c}")


def cmd_list():
    reqs = find_requirements()
    by_name = defaultdict(list)
    for path in reqs:
        rel = str(path.relative_to(PROJECT_ROOT))
        for e in parse_requirements(path):
            if e["type"] == "package":
                by_name[e["name"]].append({"spec": e["specifier"], "source": rel})

    print(f"{'Package':<35} {'Spec':<20} {'Locations'}")
    print("-" * 90)
    for name in sorted(by_name.keys()):
        entries = by_name[name]
        specs = sorted(set(e["spec"] for e in entries)) or [""]
        sources = sorted(set(e["source"] for e in entries))
        print(f"{name:<35} {specs[0]:<20} {', '.join(sources)}")
        for s in specs[1:]:
            print(f"{'':<35} {s:<20}")


def cmd_check():
    # F29 (review 2026-12-03): check by DISTRIBUTION name via importlib.metadata,
    # not by a guessed import name. The old find_spec(name.replace('-','_'))
    # reported installed packages as missing whenever the import name differs
    # from the distribution (google-search-results→serpapi, python-docx→docx,
    # python-jose→jose). metadata.version() normalizes -/_ and is authoritative.
    import importlib.metadata as md
    reqs = find_requirements()
    missing = []
    for path in reqs:
        for e in parse_requirements(path):
            if e["type"] != "package":
                continue
            try:
                md.version(e["name"])
            except md.PackageNotFoundError:
                missing.append((e["name"], str(path.relative_to(PROJECT_ROOT)), e["raw"]))
    if missing:
        print(f"Missing packages ({len(missing)}):\n")
        for name, src, raw in missing:
            print(f"  {name:<30} required by {src}")
            print(f"    install: pip install '{raw}'")
    else:
        print("All packages installed.")


def cmd_freeze():
    reqs = find_requirements()
    required = {}
    for path in reqs:
        for e in parse_requirements(path):
            if e["type"] == "package":
                required[e["name"]] = e["specifier"]

    result = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format=json"],
        capture_output=True, text=True,
    )
    import json
    installed = {p["name"].lower(): p["version"] for p in json.loads(result.stdout)}

    print(f"{'Package':<35} {'Required':<20} {'Installed'}")
    print("-" * 75)
    for name in sorted(required.keys()):
        spec = required[name] or "*"
        ver = installed.get(name, "NOT INSTALLED")
        print(f"{name:<35} {spec:<20} {ver}")


def cmd_outdated():
    result = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--outdated", "--format=json"],
        capture_output=True, text=True,
    )
    import json
    try:
        packages = json.loads(result.stdout)
    except json.JSONDecodeError:
        print("Could not check outdated packages.")
        return

    if not packages:
        print("All packages are up to date.")
        return

    print(f"{'Package':<30} {'Installed':<15} {'Latest'}")
    print("-" * 60)
    for p in sorted(packages, key=lambda x: x["name"]):
        print(f"{p['name']:<30} {p['version']:<15} {p['latest_version']}")


def main():
    commands = {
        "install": ("Install all requirements (all manifests, one CPU-safe pip resolution)", cmd_install),
        "sync": ("Install only when requirements manifests changed", cmd_sync),
        "merge": ("Merge all into requirements.merged.txt", cmd_merge),
        "check": ("Check which packages are missing", cmd_check),
        "list": ("List all unique packages", cmd_list),
        "freeze": ("Show installed vs required versions", cmd_freeze),
        "outdated": ("Check for outdated packages", cmd_outdated),
        "status": ("Show overview of all requirements files", cmd_status),
    }

    parser = argparse.ArgumentParser(
        description="Manage all requirements.txt files across the project",
    )
    parser.add_argument(
        "command",
        choices=list(commands.keys()),
        nargs="?",
        default="status",
        help="Command to run (default: status)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="sync: run pip even if the manifests are unchanged",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="sync: show full pip output",
    )
    args = parser.parse_args()

    if args.command == "sync":
        # No banner: sync emits its own [deps] status lines (startlauncher runs
        # this before every start, so the check must be visible in early logs).
        commands[args.command][1](force=args.force, verbose=args.verbose)
        return

    desc, func = commands[args.command]
    print(f"# {desc}\n")
    func()


if __name__ == "__main__":
    main()
