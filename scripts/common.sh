#!/usr/bin/env bash
# scripts/common.sh — shared helpers for the scripts/*.sh entry points.
# Sourced, never executed. cwd-independent repo-root resolution + exact-
# semantics .env reads (python-dotenv, eval-safe quoting).
#
# Precedence: CLI flag > process env > .env value > default

# Repo root from this file's own location: scripts/.. (parent of scripts/)
SMC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

smc_die() { echo "ERROR: $*" >&2; exit 1; }

# smc_python_ok MAJOR MINOR — true when the active python3 is at least MAJOR.MINOR.
smc_python_ok() {
    python3 -c "import sys; sys.exit(0 if sys.version_info[:2] >= ($1, $2) else 1)" 2>/dev/null
}

# smc_find_newer_python MAJOR MINOR — print the newest python3.X on PATH that
# satisfies MAJOR.MINOR+, or return 1 when none exists.
smc_find_newer_python() {
    local major="$1" minor="$2" cand
    for cand in python3.16 python3.15 python3.14 python3.13 python3.12 \
                python3.11 python3.10 python3; do
        command -v "$cand" >/dev/null 2>&1 || continue
        if "$cand" -c "import sys; sys.exit(0 if sys.version_info[:2] >= ($major, $minor) else 1)" 2>/dev/null; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

# smc_python_with_dotenv — print a Python interpreter that can import
# python-dotenv. The repo venv must be considered before system Python because
# the host Python can be older/minimal even when the launcher venv is ready.
smc_python_with_dotenv() {
    local cand system_python
    local -a candidates=()

    if [ -n "${VIRTUAL_ENV:-}" ]; then
        candidates+=("$VIRTUAL_ENV/bin/python3" "$VIRTUAL_ENV/bin/python")
    fi
    candidates+=("$SMC_ROOT/.venv/bin/python3" "$SMC_ROOT/.venv/bin/python")
    system_python="$(command -v python3 2>/dev/null || true)"
    if [ -n "$system_python" ]; then
        candidates+=("$system_python")
    fi

    for cand in "${candidates[@]}"; do
        [ -x "$cand" ] || continue
        if "$cand" -c 'import dotenv' >/dev/null 2>&1; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

# smc_env_export KEY... — emit `export KEY='value'` lines for keys found in
# $SMC_ROOT/.env that are NOT already set in the process environment (real
# env beats .env). shlex-quoted, eval-safe. Uses python-dotenv (a project
# dependency) so parsing matches what the apps see.
smc_env_export() {
    local env_python
    [ -f "$SMC_ROOT/.env" ] || return 0
    if ! env_python="$(smc_python_with_dotenv)"; then
        echo "ERROR: .env exists, but python-dotenv is unavailable in the active, repo, and system Python interpreters." >&2
        echo "       Activate the project venv or install the project requirements, then retry." >&2
        return 1
    fi

    "$env_python" - "$SMC_ROOT" "$@" <<'SMC_ENV_PY'
import os
import shlex
import sys
from pathlib import Path

root = Path(sys.argv[1])
keys = sys.argv[2:]
env_path = root / ".env"

if not env_path.is_file():
    sys.exit(0)

from dotenv import dotenv_values

values = {k: v for k, v in dotenv_values(str(env_path)).items() if v is not None}

for key in keys:
    if key not in os.environ and key in values:
        print(f"export {key}={shlex.quote(values[key])}")
SMC_ENV_PY
}
