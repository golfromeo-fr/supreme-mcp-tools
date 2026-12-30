# scripts/ — mainline entry-point scripts

Parameterizable replacements for the old gitignored root one-liners, driven by
the repo `.env` (placeholders template: [`../.env.example`](../.env.example)).

**Precedence everywhere: CLI flag > process env > `.env` > default.**
Unrecognized arguments are forwarded verbatim to the underlying engine, so
future engine flags work without editing these scripts.

## Fresh-machine recipe

```bash
git clone <repo> && cd supreme-mcp-tools
python3 requirements_manager.py install   # all manifests, one CPU-safe resolution
cp .env.example .env          # fill in the CHANGE-ME placeholders
./startlauncher               # or: scripts/startlauncher.sh
```

`requirements_manager.py install` (and `sync`) installs every `requirements.txt`
in ONE pip invocation so `tools/ragmcp/requirements.txt`'s CPU-only index
(`--extra-index-url .../whl/cpu`) applies to the whole resolution — a root-only
`pip install -r requirements.txt` resolves CUDA torch from PyPI on a fresh env.

The root wrappers (`./startlauncher`, `./startui`, `./startpodui`,
`./setup_opencode_mcp.sh`) are tracked 2-line shims — a fresh clone can use
them immediately; `scripts/*.sh` hold the real logic.

## startlauncher.sh

Host launcher. Default command is byte-identical to the historical
`startlauncher`: `launchmcp.py --health-check-logs disable simplemcp ragmcp
seekmcp memorymcp databasemcp convertermcp`.

| Flag | Effect |
|------|--------|
| `-t, --tools LIST` | tools to launch (space/comma separated); default `$STARTLAUNCHER_TOOLS` or the six above |
| `--all` | launch ALL discovered tools (no positional filter) |
| `--engine legacy\|modern` | `legacy` = `launchmcp.py` (default; only entry with `--dry-run`/`--list-tools`/`--health-check-*`/`--no-sync-tools`); `modern` = `python -m launcher` |
| `--verbose` | legacy: `--verbose` · modern: `--debug` |
| `--quiet` | export `MCP_DISABLE_REQUEST_LOGS=1` — no per-request access lines at all |
| `--skip-deps` | skip the dependency sync before starting (see below) |
| anything else | forwarded verbatim (`--dry-run`, `--list-tools`, `--no-management`, `--no-sync-tools`, `--log-level`, `--host`, `--management-port`, `--transport`, `--health-check-logs`, `--health-check-interval`, `--debug`, …) |

Env knobs: `STARTLAUNCHER_TOOLS`, `STARTLAUNCHER_ENGINE`,
`STARTLAUNCHER_HEALTH_CHECK_LOGS`, `STARTLAUNCHER_VERBOSE`,
`STARTLAUNCHER_SKIP_DEPS`.

Dependency sync: before `exec`, startlauncher runs
`python3 requirements_manager.py sync`. It hashes every `requirements.txt`
manifest (content + relative path) plus the active interpreter and compares
against the gitignored `.deps_state.json`. Matching fingerprint → a short
`[deps]` boxed status (UP TO DATE, manifest/package counts, interpreter, last
sync time) and no pip/network work. Changed (e.g. after `git pull`, branch
switch, or a manual manifest edit) → `pip install --upgrade pip` first
(best-effort: a failure warns and continues), then one `pip install -r <all
manifests>` call (CPU-safe combined resolution); state is updated on success
only. Skipped inside containers (`/.dockerenv`, `/run/.containerenv`), with
`--skip-deps` or `STARTLAUNCHER_SKIP_DEPS=1`. Failure warns and continues
with the installed packages. Force a re-run: `python3 requirements_manager.py
sync --force` (add `--verbose` for full pip output).

Python version bootstrap: before the dependency sync, startlauncher reads
`MIN_PYTHON` from `requirements_manager.py` (currently `3.11`). If the active
`python3` is older, it switches to / creates a repo `.venv` from a newer
`python3.X` on PATH (or via `uv venv`), so sync + launcher run on the newer
interpreter; if none is available it exits with a clear error. `requirements_manager.py`
itself also refuses to sync on a Python below `MIN_PYTHON`.

Access-log noise: `GET /health` 404s (external probers hitting the MCP port)
are skipped by the access middleware by default
(`MCP_ACCESS_LOG_SKIP_404_PATHS`, default `/health`; empty = log everything);
`--quiet` removes the whole per-request trail.

## startui.sh / startpodui.sh

| Flag | Effect |
|------|--------|
| `--port N` | exports `MCP_UI_PORT` / `MCP_PODUI_PORT` (defaults 8400 / 8401) |
| `--host H` | exports `MCP_UI_HOST` / `MCP_PODUI_HOST` (default 127.0.0.1) |

Both `cd` to the repo root before exec so the apps' own `.env` loading works
regardless of caller cwd. Everything else (credentials, API URL/key) comes
from `.env` exactly as before.

## setup_opencode.sh

opencode MCP client bootstrap (root wrapper: `./setup_opencode_mcp.sh`).

| Flag | Effect |
|------|--------|
| `--tools LIST` | MCP tools to expose (default `$OPENCODE_MCP_TOOLS` else seekmcp simplemcp ragmcp memorymcp) |
| `--config PATH` | opencode config path (default `~/.config/opencode/opencode.jsonc`) |
| `--no-restart` | only (re)write the config; don't touch a running launcher |
| `--no-keys` | keyless MCP entries (default attaches `X-API-Key` from `tools/<name>/config.json` when real) |
| `--force` | replace an existing unparseable config instead of aborting |
| `--dry-run` | print the exact JSONC (keys redacted); zero side effects |

Behavior: ports derived from `config/ports.json`; timestamped `.bak-<ts>` of
the config before any write; MERGE (existing non-mcp settings preserved;
unparseable existing config → abort with `--force` escape hatch); launcher
restart uses narrowed pkill patterns (`python -m launcher`, `launchmcp\.py`),
then a bounded 8200 `/health` wait; written config chmod 600.

## Root wrappers (tracked convenience shims)

`./startlauncher` → `scripts/startlauncher.sh`, `./startui` →
`scripts/startui.sh`, `./startpodui` → `scripts/startpodui.sh`,
`./setup_opencode_mcp.sh` → `scripts/setup_opencode.sh` — each a 2-line
`exec "$(cd "$(dirname "$0")" && pwd)/scripts/<name>.sh" "$@"` shim, so the
short names work from a fresh clone while the logic stays in one place.
