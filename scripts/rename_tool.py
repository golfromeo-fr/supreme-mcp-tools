#!/usr/bin/env python3
"""rename_tool.py — migrate machine-local state after a tool rename.

A tool rename updates tracked files first (``git mv tools/OLD tools/NEW``,
rename ``NEW_fastmcp.py``, rewrite the tracked references, bump ports.json
keys). What git cannot carry is machine-local, gitignored state keyed by the
OLD tool name. This script rewrites that state in one idempotent pass:

    ~/.config/supreme-mcp-tools/tools_config.json   disabled_tools/tools keys
    ~/.config/supreme-mcp-tools/users.json          per-user servers + masked_functions
    ~/.config/supreme-mcp-tools/<OLD>.json          per-tool extension state (mutations)
    ~/.config/supreme-mcp-tools/utcp-client.json    manual name + ${UTCP_OLD_API_KEY}
    ~/.config/supreme-mcp-tools/utcp-client.env     UTCP_* variable names
    <repo>/.env                                     OLD_API_KEY / UTCP_OLD_API_KEY,
                                                    STARTLAUNCHER_TOOLS, OPENCODE_MCP_TOOLS

NOT edited (reported only — owned by other applications):
    harness configs still mentioning OLD (ZCode, opencode, kilo, Copilot, VS Code, ...)
    a stale ``tools/OLD/`` directory and ``my-bundles/`` snapshots naming OLD

Never wired into startlauncher: a rename is a one-time event; run this once,
by hand, right after the repo rename (and on every machine that holds local
state). Default applies with timestamped ``.bak-<YYYYMMDD-HHMMSS>`` backups
next to every file it edits; ``--dry-run`` prints the plan and writes nothing.
Idempotent: a second run reports no remaining repo-owned state.

Usage:
    python3 scripts/rename_tool.py OLD NEW [--dry-run]
                                      [--repo-root DIR] [--config-dir DIR] [--home DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

# .env list variables whose value is a tool-name list.
LIST_ENV_VARS = ("STARTLAUNCHER_TOOLS", "OPENCODE_MCP_TOOLS")

# Client configs that are reported (never edited) — other apps own these.
CLIENT_CONFIG_RELPATHS = (
    ".zcode/cli/config.json",
    ".config/opencode/opencode.json",
    ".config/opencode/opencode.jsonc",
    ".config/kilo/kilo.jsonc",
    ".copilot/mcp-config.json",
    ".config/Code/User/mcp.json",
    ".config/Claude/claude_desktop_config.json",
    ".cursor/mcp.json",
)

_ENV_LINE_RE = re.compile(
    r"^(?P<lead>\s*(?:export\s+)?)(?P<key>[A-Za-z_][A-Za-z0-9_]*)(?P<eq>\s*=)(?P<val>.*)$"
)


# --- naming conventions (mirror the runtime) --------------------------------

def env_suffix(tool: str) -> str:
    """UPPER_SNAKE form used by <NAME>_API_KEY env vars (server_factory.py)."""
    return tool.upper().replace("-", "_")


def utcp_var(tool: str) -> str:
    """Plain UTCP placeholder variable (tools/shared/utcp_endpoint.py)."""
    return f"UTCP_{env_suffix(tool)}_API_KEY"


def utcp_namespaced_var(tool: str) -> str:
    """Provider-namespaced UTCP variable (setup_utcp_client.sh doubles '_')."""
    return f"{tool.replace('_', '__')}_{utcp_var(tool)}"


class _Run:
    """Tracks mode/output/action count for one migration pass."""

    def __init__(self, dry_run: bool, out) -> None:
        self.dry_run = dry_run
        self.out = out
        self.actions = 0
        self.backup_suffix = ".bak-" + time.strftime("%Y%m%d-%H%M%S")

    def say(self, msg: str) -> None:
        """A planned/applied change line (prefixed in --dry-run)."""
        print(("[dry-run] " if self.dry_run else "") + msg, file=self.out)

    def note(self, msg: str) -> None:
        """Report-only line: same output in both modes, never a change."""
        print(msg, file=self.out)


# --- file helpers ------------------------------------------------------------

def _backup(run: _Run, path: Path) -> None:
    bak = path.with_name(path.name + run.backup_suffix)
    if not bak.exists():
        shutil.copy2(path, bak)


def _atomic_write(path: Path, text: str) -> None:
    """Write via sibling temp + os.replace, preserving the original mode."""
    mode = path.stat().st_mode if path.exists() else None
    tmp = path.with_name(path.name + ".rename_tool.tmp")
    tmp.write_text(text, encoding="utf-8")
    if mode is not None:
        os.chmod(tmp, mode & 0o7777)
    os.replace(tmp, path)


def _commit(run: _Run, path: Path, text: str) -> None:
    """Apply a text rewrite (no-op in --dry-run). Caller logged the action."""
    if run.dry_run:
        return
    _backup(run, path)
    _atomic_write(path, text)


def _dump_json(data) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _load_json(run: _Run, path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        run.note(f"WARNING: cannot parse {path}: {exc} — skipped")
        return None


def _merge_lists(first, second) -> list:
    out = list(first)
    for item in second:
        if item not in out:
            out.append(item)
    return out


def _rename_map_key(mapping: dict, old: str, new: str) -> bool:
    """Rename a dict key in place (order preserved); merge list values if both exist."""
    if old not in mapping:
        return False
    old_value = mapping[old]
    if new in mapping:
        if isinstance(old_value, list) and isinstance(mapping[new], list):
            mapping[new] = _merge_lists(mapping[new], old_value)
        del mapping[old]
    else:
        rebuilt = {}
        for key, value in mapping.items():
            rebuilt[new if key == old else key] = value
        mapping.clear()
        mapping.update(rebuilt)
    return True


# --- state migrations ---------------------------------------------------------

def _migrate_tools_config(run: _Run, path: Path, old: str, new: str) -> None:
    if not path.is_file():
        return
    data = _load_json(run, path)
    if not isinstance(data, dict):
        return
    changed = []
    for section in ("disabled_tools", "tools"):
        section_map = data.get(section)
        if isinstance(section_map, dict) and old in section_map:
            _rename_map_key(section_map, old, new)
            changed.append(section)
    if not changed:
        return
    run.say(f"{path.name}: renamed '{old}' -> '{new}' in {', '.join(changed)}")
    run.actions += 1
    _commit(run, path, _dump_json(data))


def _migrate_users(run: _Run, path: Path, old: str, new: str) -> None:
    if not path.is_file():
        return
    data = _load_json(run, path)
    if not isinstance(data, dict):
        return
    users = data.get("users")
    if not isinstance(users, dict):
        return
    touched = []
    for username, user in users.items():
        if not isinstance(user, dict):
            continue
        what = []
        servers = user.get("servers")
        if isinstance(servers, list) and old in servers:
            merged = []
            for name in servers:
                renamed = new if name == old else name
                if renamed not in merged:
                    merged.append(renamed)
            user["servers"] = merged
            what.append("servers")
        masked = user.get("masked_functions")
        if isinstance(masked, dict) and old in masked:
            _rename_map_key(masked, old, new)
            what.append("masked_functions")
        if what:
            touched.append(f"{username} ({', '.join(what)})")
    if not touched:
        return
    run.say(f"{path.name}: renamed '{old}' -> '{new}' for user(s): {', '.join(touched)}")
    run.actions += 1
    _commit(run, path, _dump_json(data))


def _migrate_tool_state(run: _Run, config_dir: Path, old: str, new: str) -> None:
    """Per-tool extension state <config_dir>/<tool>.json (distributed_registry)."""
    src = config_dir / f"{old}.json"
    dst = config_dir / f"{new}.json"
    if not src.is_file():
        return
    if not dst.exists():
        run.say(f"tool state: {src.name} -> {dst.name}")
        run.actions += 1
        if not run.dry_run:
            _backup(run, src)
            src.rename(dst)
        return
    old_data = _load_json(run, src)
    new_data = _load_json(run, dst)
    if not isinstance(old_data, dict) or not isinstance(new_data, dict):
        run.note(f"WARNING: {src.name} and {dst.name} both exist and cannot be merged — left untouched")
        return
    old_muts = old_data.get("mutations") if isinstance(old_data.get("mutations"), list) else []
    new_muts = new_data.get("mutations") if isinstance(new_data.get("mutations"), list) else []
    seen = {json.dumps(m, sort_keys=True, default=str) for m in new_muts}
    merged = list(new_muts)
    for mut in old_muts:
        key = json.dumps(mut, sort_keys=True, default=str)
        if key not in seen:
            merged.append(mut)
            seen.add(key)
    merged.sort(key=lambda m: m.get("timestamp", 0) if isinstance(m, dict) else 0)
    new_data["mutations"] = merged
    run.say(f"tool state: merged {src.name} into {dst.name} ({len(merged)} mutations)")
    run.actions += 1
    if not run.dry_run:
        _backup(run, dst)
        _backup(run, src)
        _atomic_write(dst, _dump_json(new_data))
        src.unlink()


def _replace_strings(obj, old: str, new: str):
    """Recursively str.replace over JSON-like data."""
    if isinstance(obj, dict):
        return {k: _replace_strings(v, old, new) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_strings(v, old, new) for v in obj]
    if isinstance(obj, str):
        return obj.replace(old, new)
    return obj


def _migrate_utcp(run: _Run, config_dir: Path, old: str, new: str) -> None:
    """UTCP client config + env generated by setup_utcp_client.sh."""
    old_placeholder = "${" + utcp_var(old) + "}"
    new_placeholder = "${" + utcp_var(new) + "}"

    json_path = config_dir / "utcp-client.json"
    if json_path.is_file():
        data = _load_json(run, json_path)
        if isinstance(data, dict):
            before = json.dumps(data, sort_keys=True)
            templates = data.get("manual_call_templates")
            if isinstance(templates, list):
                for template in templates:
                    if isinstance(template, dict) and template.get("name") == old:
                        template["name"] = new
            data = _replace_strings(data, old_placeholder, new_placeholder)
            if json.dumps(data, sort_keys=True) != before:
                run.say(f"utcp-client.json: manual '{old}' -> '{new}' (+ placeholder)")
                run.actions += 1
                _commit(run, json_path, _dump_json(data))

    env_path = config_dir / "utcp-client.env"
    if env_path.is_file():
        renames = {
            utcp_var(old): utcp_var(new),
            utcp_namespaced_var(old): utcp_namespaced_var(new),
        }
        text = env_path.read_text(encoding="utf-8", errors="replace")
        seen = set()
        out_lines = []
        changed = False
        for line in text.splitlines():
            match = _ENV_LINE_RE.match(line)
            if match and not line.lstrip().startswith("#"):
                key = match.group("key")
                renamed = renames.get(key, key)
                if renamed != key:
                    changed = True
                if renamed in seen:
                    continue  # duplicate after rename — keep first
                seen.add(renamed)
                line = match.group("lead") + renamed + match.group("eq") + match.group("val")
            out_lines.append(line)
        if changed:
            run.say(f"utcp-client.env: renamed UTCP variables for '{old}' -> '{new}'")
            run.actions += 1
            _commit(run, env_path, "\n".join(out_lines) + ("\n" if text.endswith("\n") else ""))


def _migrate_dotenv(run: _Run, path: Path, old: str, new: str) -> None:
    """Repo-root .env: API_KEY env vars and tool-list values."""
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    var_renames = {
        f"{env_suffix(old)}_API_KEY": f"{env_suffix(new)}_API_KEY",
        utcp_var(old): utcp_var(new),
        utcp_namespaced_var(old): utcp_namespaced_var(new),
    }
    token_re = re.compile(rf"(?<![\w-]){re.escape(old)}(?![\w-])")
    changed = []
    out_lines = []
    for line in text.splitlines():
        match = _ENV_LINE_RE.match(line)
        if not match or line.lstrip().startswith("#"):
            out_lines.append(line)
            continue
        key = match.group("key")
        value = match.group("val")
        new_key = var_renames.get(key, key)
        new_value = token_re.sub(new, value) if new_key in LIST_ENV_VARS else value
        if new_key != key or new_value != value:
            changed.append(new_key)
            line = match.group("lead") + new_key + match.group("eq") + new_value
        out_lines.append(line)
    if not changed:
        return
    run.say(f"{path.name}: updated {', '.join(changed)}")
    run.actions += 1
    _commit(run, path, "\n".join(out_lines) + ("\n" if text.endswith("\n") else ""))


# --- report-only checks (never edited) -----------------------------------------

def _report_clients(run: _Run, home: Path, old: str) -> None:
    hits = []
    for rel in CLIENT_CONFIG_RELPATHS:
        path = home / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if old not in text:
            continue
        lines = [i for i, line in enumerate(text.splitlines(), 1) if old in line]
        hits.append((path, lines))
    if not hits:
        return
    run.note(f"REPORT — client configs still mention '{old}' (not edited; owned by other apps):")
    for path, lines in hits:
        shown = ", ".join(str(n) for n in lines[:6]) + ("..." if len(lines) > 6 else "")
        run.note(f"  {path}: line(s) {shown}")


def _report_stale_dir(run: _Run, repo_root: Path, old: str) -> None:
    directory = repo_root / "tools" / old
    if not directory.is_dir():
        return
    files = sorted(str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file())
    if files:
        shown = ", ".join(files[:6]) + ("..." if len(files) > 6 else "")
        run.note(f"REPORT — stale tools/{old}/ directory exists: {shown} — untracked leftovers; delete when nothing needs salvaging")
    else:
        run.note(f"REPORT — stale empty tools/{old}/ directory exists — safe to remove")


def _report_bundles(run: _Run, repo_root: Path, old: str) -> None:
    bundles = repo_root / "my-bundles"
    if not bundles.is_dir():
        return
    hits = []
    for path in bundles.rglob("*"):
        if not path.is_file():
            continue
        if old in path.name:
            hits.append(path)
            continue
        if path.suffix.lower() in {".json", ".jsonc", ".yml", ".yaml", ".txt", ".md", ".env"} and path.stat().st_size <= 2_000_000:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if old in text:
                hits.append(path)
    if hits:
        run.note(f"REPORT — my-bundles/: {len(hits)} file(s) still mention '{old}' (historical snapshots — re-harvest if reused)")


# --- entry point ----------------------------------------------------------------

def migrate(old: str, new: str, *, repo_root, config_dir, home,
            tools_config_path=None, users_path=None,
            dry_run: bool = False, out=None) -> int:
    """Run every migration/report step. Returns 0 (errors are reported inline)."""
    run = _Run(dry_run=dry_run, out=out or sys.stdout)
    repo_root = Path(repo_root)
    config_dir = Path(config_dir)
    home = Path(home)
    tools_config = Path(tools_config_path) if tools_config_path else config_dir / "tools_config.json"
    users = Path(users_path) if users_path else config_dir / "users.json"

    _migrate_tools_config(run, tools_config, old, new)
    _migrate_users(run, users, old, new)
    _migrate_tool_state(run, config_dir, old, new)
    _migrate_utcp(run, config_dir, old, new)
    _migrate_dotenv(run, repo_root / ".env", old, new)

    _report_clients(run, home, old)
    _report_stale_dir(run, repo_root, old)
    _report_bundles(run, repo_root, old)

    if run.actions == 0:
        run.note("no repo-owned state needed renaming")
    elif dry_run:
        run.note(f"{run.actions} change(s) planned (dry-run — nothing written)")
    else:
        run.note(f"{run.actions} change(s) applied; backups *{run.backup_suffix}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="rename_tool.py",
        description="Migrate machine-local state after a tool rename (old -> new).",
    )
    parser.add_argument("old", help="old tool name (e.g. webmcp)")
    parser.add_argument("new", help="new tool name (e.g. seekmcp)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    parser.add_argument("--repo-root", default=None, help="repo root (default: parent of scripts/)")
    parser.add_argument("--config-dir", default=None,
                        help="state dir (default: ~/.config/supreme-mcp-tools)")
    parser.add_argument("--home", default=None,
                        help="home dir used for the client-config report (default: $HOME)")
    args = parser.parse_args(argv)

    for name in (args.old, args.new):
        if not NAME_RE.match(name):
            parser.error(f"invalid tool name '{name}' (lowercase letters/digits/_/-)")
    if args.old == args.new:
        parser.error("OLD and NEW are the same name")

    repo_root = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent
    home = Path(args.home) if args.home else Path.home()
    config_dir = Path(args.config_dir) if args.config_dir else home / ".config" / "supreme-mcp-tools"

    return migrate(
        args.old, args.new,
        repo_root=repo_root, config_dir=config_dir, home=home,
        tools_config_path=os.environ.get("MCP_TOOLS_CONFIG_PATH") or None,
        users_path=os.environ.get("MCP_USERS_STORE") or None,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
