#!/usr/bin/env bash
# startlauncher.sh — parameterizable host launcher entry point.
#
# Real logic lives here; the root `startlauncher` is a thin wrapper
# (startcluster precedent: wrapper at root, logic in a subdir, no drift).
#
# Default reproduces the historical root script byte-for-byte:
#   ./launchmcp.py --health-check-logs disable simplemcp ragmcp seekmcp memorymcp databasemcp convertermcp
#
# Precedence: CLI flag > process env > .env > default.
# Unrecognized args are forwarded verbatim to the engine.

set -euo pipefail

. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# --- knobs: process env beats .env, flags beat both --------------------------
SMC_ENV_EXPORTS="$(smc_env_export STARTLAUNCHER_TOOLS STARTLAUNCHER_ENGINE \
                                  STARTLAUNCHER_HEALTH_CHECK_LOGS STARTLAUNCHER_VERBOSE \
                                  STARTLAUNCHER_SKIP_DEPS)" \
    || smc_die "could not load .env; check Python/python-dotenv availability"
eval "$SMC_ENV_EXPORTS"
unset SMC_ENV_EXPORTS

ENGINE="${STARTLAUNCHER_ENGINE:-legacy}"
TOOLS="${STARTLAUNCHER_TOOLS:-simplemcp ragmcp seekmcp memorymcp databasemcp convertermcp}"
HEALTH_LOGS="${STARTLAUNCHER_HEALTH_CHECK_LOGS:-disable}"
VERBOSE=0
case "${STARTLAUNCHER_VERBOSE:-0}" in
    1|true|yes) VERBOSE=1 ;;
esac
SKIP_DEPS=0
case "${STARTLAUNCHER_SKIP_DEPS:-0}" in
    1|true|yes) SKIP_DEPS=1 ;;
esac

PASS=()
SAW_HEALTH_LOGS=0

usage() {
    cat <<'USAGE'
startlauncher.sh — host launcher entry point

usage: scripts/startlauncher.sh [options]

First-class options:
  -t, --tools LIST        tools to launch, space/comma separated
                          (default: $STARTLAUNCHER_TOOLS, else
                          simplemcp ragmcp seekmcp memorymcp databasemcp convertermcp)
  --all                   launch ALL discovered tools (no positional filter)
  --engine legacy|modern  legacy = ./launchmcp.py (default; the only entry with
                          --dry-run/--list-tools/--health-check-*/--no-sync-tools)
                          modern = python -m launcher
  --verbose               legacy: --verbose · modern: --debug
  --quiet                 silence the per-request access log entirely
                          (MCP_DISABLE_REQUEST_LOGS=1). GET /health 404s are
                          already skipped by default — see the
                          MCP_ACCESS_LOG_SKIP_404_PATHS note in AGENTS.md.
  --skip-deps             skip the automatic dependency sync before starting
                          (otherwise requirements_manager.py sync prints a
                          [deps] status line and runs pip only when a
                          requirements manifest changed since the last sync)
  -h, --help              this help

Everything else is forwarded verbatim to the engine. Mind the engine split
(F40, review 2026-12-03 — `python -m launcher` rejects the legacy-only flags):
  BOTH engines:  --no-management, --log-level L, --host H, --management-port N,
                 --transport MODE
  LEGACY only:   --dry-run, --list-tools, --no-sync-tools, --verbose,
                 --health-check-logs {enable,disable,errors-only},
                 --health-check-interval S
                 (use --engine legacy for these; modern exits with an argparse
                 error if they are forwarded)

Precedence: flag > process env > .env (STARTLAUNCHER_* keys) > default.
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        -t|--tools)
            [ $# -ge 2 ] || smc_die "--tools needs a value"
            TOOLS="$2"; shift 2 ;;
        --tools=*) TOOLS="${1#*=}"; shift ;;
        --all) TOOLS=""; shift ;;
        --engine)
            [ $# -ge 2 ] || smc_die "--engine needs legacy|modern"
            ENGINE="$2"; shift 2 ;;
        --engine=*) ENGINE="${1#*=}"; shift ;;
        --verbose) VERBOSE=1; shift ;;
        --quiet) export MCP_DISABLE_REQUEST_LOGS=1; shift ;;
        --skip-deps) SKIP_DEPS=1; shift ;;
        # Preview-only legacy flags: never modify the environment for a preview.
        --dry-run|--list-tools) SKIP_DEPS=1; PASS+=("$1"); shift ;;
        --health-check-logs)
            [ $# -ge 2 ] || smc_die "--health-check-logs needs a value"
            PASS+=(--health-check-logs "$2"); SAW_HEALTH_LOGS=1; shift 2 ;;
        --health-check-logs=*) PASS+=("$1"); SAW_HEALTH_LOGS=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; PASS+=("$@"); break ;;
        *) PASS+=("$1"); shift ;;
    esac
done

case "$ENGINE" in
    legacy)
        ENGINE_CMD=("$SMC_ROOT/launchmcp.py")
        if [ "$VERBOSE" = 1 ]; then
            PASS=(--verbose "${PASS[@]}")
        fi
        if [ "$SAW_HEALTH_LOGS" = 0 ]; then
            # Prepend, never append: argparse can't parse positionals that
            # follow optionals (intermix limitation) — a forwarded bare word
            # before the flags used to die with "unrecognized arguments".
            # HEALTH_LOGS already honors the STARTLAUNCHER_HEALTH_CHECK_LOGS
            # knob (env/.env > default 'disable').
            PASS=(--health-check-logs "$HEALTH_LOGS" "${PASS[@]}")
        fi
        ;;
    modern)
        ENGINE_CMD=(python3 -m launcher)
        if [ "$VERBOSE" = 1 ]; then
            PASS+=(--debug)
        fi
        ;;
    *) smc_die "unknown engine '$ENGINE' (legacy|modern)" ;;
esac

cd "$SMC_ROOT"

# Python version bootstrap: MIN_PYTHON lives in requirements_manager.py
# (single source of truth). When the active python3 is too old, reuse a
# suitable repo .venv, or create one from a newer python3.X found on PATH
# (or via uv); if none exists, stop with a clear error. Runs before the
# dependency sync so sync + launcher both use the bumped interpreter.
MIN_PY="$(sed -n 's/^MIN_PYTHON = (\([0-9][0-9]*\), \([0-9][0-9]*\)).*/\1.\2/p' \
          "$SMC_ROOT/requirements_manager.py" | head -n1)"
if [ -n "$MIN_PY" ]; then
    MIN_MAJ="${MIN_PY%%.*}"
    MIN_MIN="${MIN_PY#*.}"
    if ! smc_python_ok "$MIN_MAJ" "$MIN_MIN"; then
        CUR_PY="$(python3 -c 'import platform; print(platform.python_version())' 2>/dev/null || echo unknown)"
        VENV_DIR="$SMC_ROOT/.venv"
        VENV_PY="$VENV_DIR/bin/python3"
        if [ -x "$VENV_PY" ] && "$VENV_PY" -c "import sys; sys.exit(0 if sys.version_info[:2] >= ($MIN_MAJ, $MIN_MIN) else 1)" 2>/dev/null; then
            echo "[deps] Python $MIN_PY+ required (active $CUR_PY) — switching to existing $VENV_PY" >&2
        else
            NEW_PY="$(smc_find_newer_python "$MIN_MAJ" "$MIN_MIN" || true)"
            if [ -n "$NEW_PY" ]; then
                if [ -e "$VENV_DIR" ]; then
                    echo "[deps] ERROR: Python $MIN_PY+ required (active $CUR_PY) and $VENV_DIR exists but is too old" >&2
                    echo "       remove/recreate it: $NEW_PY -m venv $VENV_DIR" >&2
                    exit 1
                fi
                echo "[deps] Python $MIN_PY+ required (active $CUR_PY) — creating $VENV_DIR with $NEW_PY" >&2
                if ! "$NEW_PY" -m venv "$VENV_DIR"; then
                    echo "[deps] ERROR: failed to create venv at $VENV_DIR with $NEW_PY" >&2
                    exit 1
                fi
            elif command -v uv >/dev/null 2>&1; then
                echo "[deps] Python $MIN_PY+ required (active $CUR_PY) — creating $VENV_DIR with uv" >&2
                if ! uv venv --python "$MIN_PY" "$VENV_DIR" >/dev/null 2>&1; then
                    echo "[deps] ERROR: uv could not create a Python $MIN_PY+ venv at $VENV_DIR" >&2
                    exit 1
                fi
            else
                echo "[deps] ERROR: Python $MIN_PY+ required (active $CUR_PY), and no newer python3 found on PATH" >&2
                echo "       install Python $MIN_PY+ (or uv), or activate a newer venv, then rerun ./startlauncher" >&2
                exit 1
            fi
            if [ ! -x "$VENV_PY" ]; then
                echo "[deps] ERROR: $VENV_DIR was set up but $VENV_PY is missing" >&2
                exit 1
            fi
        fi
        export VIRTUAL_ENV="$VENV_DIR"
        export PATH="$VENV_DIR/bin:$PATH"
    fi
fi

# Dependency sync: manifest-fingerprint check (requirements_manager.py sync).
# Installs all manifests in ONE CPU-safe pip resolution only when their
# content or the active interpreter changed since the last successful sync.
# No-op prints one [deps] status line and does no pip/network work; skipped
# inside containers (deps are baked into the image) and with --skip-deps /
# STARTLAUNCHER_SKIP_DEPS=1. Failure is soft: warn and start with the
# installed packages.
if [ "$SKIP_DEPS" = 0 ] && [ ! -e /.dockerenv ] && [ ! -e /run/.containerenv ]; then
    if ! python3 "$SMC_ROOT/requirements_manager.py" sync; then
        echo "WARNING: dependency sync failed — starting with the installed packages" >&2
        echo "         retry manually: python3 requirements_manager.py sync" >&2
    fi
fi

TOOL_ARGS=()
if [ -n "$TOOLS" ]; then
    if [ "$ENGINE" = "modern" ]; then
        # R6 (review 2026-11-11): the modern entry takes tools ONLY via
        # --tools (comma-separated string), not as positionals — forwarding
        # the bare names used to die with argparse "unrecognized arguments".
        TOOL_ARGS=(--tools "${TOOLS// /,}")
    else
        read -ra TOOL_ARGS <<< "${TOOLS//,/ }"
    fi
fi

echo "+ ${ENGINE_CMD[*]} ${PASS[*]} ${TOOL_ARGS[*]}" >&2

exec "${ENGINE_CMD[@]}" "${PASS[@]}" "${TOOL_ARGS[@]}"
