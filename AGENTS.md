# AGENTS.md

*Pending work: [`TODO.md`](TODO.md) at the repo root (local-only, gitignored) is the single actionable tracker. Superseded plan/architecture docs carry dated deprecation banners pointing there — do not execute them.*

## Commands

```bash
python3 requirements_manager.py install   # all manifests, one CPU-safe pip call (startlauncher auto-syncs on manifest change)

# Primary entry point (new style)
python -m launcher --tools seekmcp,simplemcp   # start specific tools
python -m launcher --management-port 8200    # start with mgmt API
python -m launcher --no-management           # skip central mgmt server
python -m launcher --debug                   # DEBUG logging

# Legacy entry point — has extra flags (--list-tools, --dry-run, --verbose,
# --no-sync-tools, --health-check-logs, --health-check-interval) that the
# `python -m launcher` CLI doesn't expose. Use it when you need a dry-run
# or a tool listing.
python launchmcp.py --list-tools             # show discovered tools
python launchmcp.py --dry-run seekmcp         # preview without starting

# UI
python -m mcp_ui                             # NiceGUI management UI (port 8400)

# Mainline start scripts (wrappers → scripts/*.sh; precedence flag > env > .env > default)
./startlauncher [-t tools|--all|--engine modern|--verbose|--skip-deps ...] # host launcher (syncs deps on manifest change)
./startui [--port N|--host H]                                     # management UI (8400)
./startpodui [--port N|--host H]                                  # pod UI (8401)
./setup_opencode_mcp.sh [--tools|--config|--no-restart|--dry-run] # opencode client bootstrap (scripts/setup_opencode.sh)

# Podman environments + config bundles (plans/pod-config-bundle-2026-09-17.md)
./startcluster work|test ...                 # the two pod environments (see deploy/README.md)
./startcluster harvest [NAME|PATH]           # snapshot config → <cwd>/my-bundles/<NAME> (default: bundle-<UTC ts>)
./startpodui                                 # pod UI (port 8401): manage work/test envs, bundles, backups
./startcluster work -b <path>                # seed the pod from a bundle (-b = short --config-bundle; same for test)

# Backend migration
python -m tools.shared.migrate_store export --out backup.jsonl
python -m tools.shared.migrate_store import --in backup.jsonl --backend turso+turso
python -m tools.shared.migrate_store verify --left postgres+qdrant --right turso+turso

# Tests
python -m pytest                             # everything (~1367 tests)
python -m pytest tests/                      # project test suite only (~1344)
python -m pytest tests/test_memory_text.py -v

# MCP tool testing — the agent itself makes native mcp__<server>__<function>
# calls; never substitute curl/wget/scripts. Repo skill:
# .agents/skills/mcp-live-tool-test (procedure, safe-args table,
# scripts/sweep_all.py + probe_eras.py). Live servers must be up.
```

## Repo skills

- [`mcp-live-tool-test`](.agents/skills/mcp-live-tool-test/SKILL.md) — live-testing the MCP servers with native `mcp__<server>__<function>` calls; use when asked to "test the tools", "do tool calls", or verify after a launcher restart.
- [`databasemcp-client-usage`](.agents/skills/databasemcp-client-usage/SKILL.md) — client-side guide for the databasemcp server (preset nicknames, lazy-bypass connections, transactions, read/write rules); read it BEFORE any database task through the `mcp__databasemcp*` tools.

There is no linter, formatter, or typecheck configured — no lint/typecheck step needed.

## Architecture

Unified launcher runs multiple MCP tools in one Python process. Each tool is a FastMCP server mounted on its own port.

```
launcher/          # orchestration: discovery, port mgmt, server lifecycle, FEF V3
tools/<name>/      # individual MCP tools (each is a self-contained server)
  <name>_fastmcp.py  # PRIMARY entry point — must export `app` from get_transport_app(mcp)
  config.json        # tool config — MUST wrap api_key under "auth": {"api_key": "..."}
  support modules    # helpers imported by the primary (never scanned by discovery)
tools/shared/      # cross-tool libraries:
                   #   store_models.py    — backend-neutral types (PointStruct, Filter, ...)
                   #   sql_store.py       — SqlStore ABC + factory
                   #   vector_store.py    — VectorStore ABC + factory
                   #   store_factory.py   — config resolution
                   #   hashing.py         — text_hash (pure function)
                   #   pii_redactor, relevance_scorer, server_factory, artifact_store, cache, html_utils
                   #   memory_models, utils, migrate_store
                   #   impls/             — concrete backends (postgres_sql, turso_sql, qdrant_vector, turso_vector, postgres_vector)
config/            # ports.json (port ranges+assignments), launcher_config.json, monitoring_config.json
plans/             # design docs (FEF V3, backend abstraction)
tests/             # pytest suite (project tests)
launcher/test_simplemcp_client.py
tests/fef_v3/      # FEF V3 test fixtures
```

### Port ranges (config/ports.json)

| Range | Purpose |
|-------|---------|
| 8000-8099 | MCP tool endpoints (mcp) |
| 8100-8199 | Tool management servers (mgmt) |
| 8200-8299 | System (central_management: 8200) |
| 8300-8399 | Metrics (metrics_server: 8300) |
| 8400-8499 | UI (management_ui: 8400) |

Port conflicts are detected via socket binding, not just config — a free config slot is not enough. A **pinned mgmt port** whose stale holder outlives the 20s busy-retry window **degrades to corridor auto-allocation** (loud WARNING; consumers follow the service registry), so a tool never loses its run over its management port — pinned **MCP** ports still fail loudly because clients hardcode them.

### Backend abstraction (Phase 0–5)

Tools use two ABCs for storage. Any SQL backend can pair with any Vector backend.

| ABC | Module | Factory |
|-----|--------|---------|
| `SqlStore` | `tools/shared/sql_store.py` | `get_sql_store()` |
| `VectorStore` | `tools/shared/vector_store.py` | `get_vector_store()` |

Concrete impls in `tools/shared/impls/`:

| Component | SQL | Vector |
|-----------|-----|--------|
| `PostgresSqlStore` | ✓ | — |
| `TursoSqlStore` | ✓ (libSQL/FTS5) | — |
| `QdrantVectorStore` | — | ✓ |
| `TursoVectorStore` | — | ✓ (libSQL vector + FTS5 sidecar) |
| `PostgresVectorStore` | — | ✓ (pgvector) |

**Supported combos:** PG+Qdrant (default), Turso+Turso (zero containers), PG+Turso, Turso+Qdrant, Qdrant-only, PG+PG(pgvector), Turso+PG(pgvector).

**Priority for backend selection:** `config.json` `storage` block > env vars (`POSTGRES_HOST`, `QDRANT_HOST`, `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN`) > default (Qdrant + optional PG).

**Migration tool:** `python -m tools.shared.migrate_store {export|import|pipe|verify}`. JSONL format with `_meta`/`_sql`/`_vec` keys. Filters `__collection_metadata__` on import (R2). Supports `--backup-before` (R12) and `--progress-every` (R9).

**Documentation:** `tools/memorymcp/BACKENDS.md` covers the full architecture, config, and migration CLI.

## Key conventions

### Tool discovery (launcher/tool_discovery.py)

- Non-recursive glob on `tools/<name>/` — only top-level `.py` files
- Filename `<name>_fastmcp.py` is canonical; `_fastmcp` suffix is stripped to derive tool name
- Auto-excluded: `*_streamable.py`, `migrate_*`, `copilot_context_injector`, `test_*`, `__init__.py`
- When both `_fastmcp.py` and bare `.py` exist, `_fastmcp` wins
- The launcher auto-detects container dirs (no `*_fastmcp.py`) vs tool dirs and descends one level
- See `tools/AGENTS.md` for the full tool-directory convention

### Transport

**Default is the versatile multi-transport app** (2026-08-30): every tool serves every
client dialect simultaneously from one FastMCP instance — client selection is by URL,
nothing to configure:

| Endpoint | Mode | Notes |
|---|---|---|
| `/mcp` | streamable HTTP, stateful | sessions, `/admin/flush-sessions`, idle TTL |
| `/mcp-stateless` | streamable HTTP, stateless | per-request fresh, no session ids (for LB/multi-process setups or handshake-less clients) |
| `/sse` + `/messages` | legacy SSE | outdated harnesses; clients self-heal via EventSource reconnect |
| `/utcp` + `/utcp/call/<tool>` | UTCP (manual + plain-HTTP calls) | 4th dialect (2026-11-04, `tools/shared/utcp_endpoint.py`): GET the manual, POST `{"body": <args>}`; auth placeholder `${UTCP_<NAME>_API_KEY}` resolved client-side; E3 per-user masks enforced at route level |

Auth (dual-header `X-API-Key` / `Authorization: Bearer`) and `mcp.access` logging cover
all endpoints. Single-transport modes remain as escape hatches via `--transport` /
`MCP_TRANSPORT` / `"transport"` key in `tools/<name>/config.json` (per-tool pinning;
legacy dict-shaped `transport` blocks in some configs are ignored). Precedence:
explicit argument > config.json key > env var > default `multi`. Single selection
point: `tools/shared/server_factory.py:get_transport_app`; the launcher only sets
`MCP_TRANSPORT` when explicitly asked, so the default reaches the tools. History:
SSE was removed 2026-08-14 (Phase -1), re-added 2026-08-30, then generalized into the
multi-transport default the same day (spike-proven against fastmcp 4.0.0b3). UTCP is the fourth dialect (2026-11-04): manual at `/utcp`, calls at `/utcp/call/<tool>` — wire format matched to the reference client (utcp-http 1.x `body_field` semantics); suppress with `MCP_DISABLE_UTCP_ENDPOINT=1` (global) or per tool via `"utcp": false` in `tools/<name>/config.json`. Client config for any harness (MCP-only via the bridge, CLI, python): `./scripts/setup_utcp_client.sh` → `docs/UTCP_CLIENTS.md`.

### Session management

Sessions live in-process (`StreamableHTTPSessionManager._server_instances`); a launcher restart invalidates every client session. Controls, wired in `tools/shared/server_factory.py:get_transport_app`:

| Control | Effect | Default |
|---|---|---|
| `POST /admin/flush-sessions` | Terminate all in-memory sessions. Stale client `Mcp-Session-Id` values then get HTTP 404 and the client re-initializes. Auth: same tool API key as `/mcp` (`Authorization: Bearer <key>` or `X-API-Key`). | enabled |
| `MCP_SESSION_IDLE_TIMEOUT` (secs) | Idle-session TTL — stale sessions self-evict instead of accumulating. `0`/unset disables. | 1800 |
| `MCP_DISABLE_FLUSH_ENDPOINT` | Suppress the flush route (TTL still applies). | unset |
| `MCP_DISABLE_UTCP_ENDPOINT` | Suppress the `/utcp` + `/utcp/call/<tool>` routes on every tool (per-tool opt-out: `"utcp": false` in config.json; no config-side opt-in). | unset |
| `MCP_ACCESS_LOG_SKIP_404_PATHS` | Comma-separated paths whose **404** responses are not logged (external `/health` probers on the MCP port are noise by design; the real health endpoint lives on the management port). Any non-404 on these paths still logs. Empty = log everything. | `/health` |
| `MCP_DISABLE_REQUEST_LOGS` | Suppress the per-request access line on the `mcp.access` logger (`POST /mcp from 127.0.0.1 session=NEW -> 200`) — the only INFO-level trace of client connects, since uvicorn access log is off and session reuse is silent. | unset |

Client-connect forensics in `logs/launcher.log`: the `mcp.access` line is the one trace that works for **every** client dialect — `[simplemcp] POST /mcp from 127.0.0.1 v=2026-07-28 session=NEW -> 200 in 3ms tools/call echo`. Fields: server name (four tools share one log), `v=` dialect (`MCP-Protocol-Version`; `2026-07-28` = modern session-less single-exchange path, which logs nothing itself), `session=` (ID prefix, `NEW` when headerless), HTTP status, duration, JSON-RPC method + tool name (from modern routing headers, else bounded body sniff), and `rpc_err=<code>` / `tool_error` markers — tool failures ride inside HTTP 200s, so without the marker they look healthy. Legacy dialect additionally gets SDK session lines: `Created new transport with session ID` (fresh session), `Rejected request with unknown or expired session ID` (stale → 404), `Session <id> idle timeout` (TTL reap). Never grep "initialize" — that word only appears in backend-store startup lines.

Flush a single tool after a restart: `curl -X POST -H "Authorization: Bearer <key>" http://127.0.0.1:<port>/admin/flush-sessions` → `{"flushed": N}`. Tests: `tests/test_session_flush.py`.

### config.json auth structure

The `api_key` MUST be nested under `"auth"` — `load_auth_config()` reads `config.get("auth", {}).get("api_key")`:

```json
{
  "auth": {
    "api_key": "tool-test-key-xxxx"
  }
}
```

A bare top-level `"api_key"` is invisible to the auth system. `tools/<name>/config.json` is machine-written by the management server API — preserve its JSON structure when editing.

`tools/*/config.json` is **gitignored runtime state** (untracked 2026-10-17 — it carries the real key; the six historical values are public in git history, rotation declined by user decision). The committed template is `tools/<name>/config.example.json` (placeholder `CHANGE-ME-<name>-api-key`); the launcher bootstraps `config.json` from it on first boot (`tool_discovery._bootstrap_config`, loud warning, never overwrites), and `<NAME>_API_KEY` / `MCP_API_KEY` env vars still beat the file. Never `git add -f` a real `config.json`; guard test: `tests/test_tool_config_examples.py`.

### Tool rename (machine-local state)

After `git mv tools/<old> tools/<new>`, renaming `<new>_fastmcp.py`, and rewriting the tracked references, run `python3 scripts/rename_tool.py OLD NEW` once on every machine that holds gitignored local state (rewrites `tools_config.json`, `users.json`, `<OLD>.json` state, `utcp-client.*`, repo `.env`; reports — never edits — harness configs, stale `tools/OLD/`, bundles). Not wired into startlauncher — renames are one-time events. Details: `scripts/README.md`.

### FastMCP tool registration

Tools register via `@mcp.tool()` decorators at import time. Submodules register their tools as a side effect of being imported. The entry point (`<name>_fastmcp.py`) imports submodules, then calls `get_transport_app(mcp)`.

### Multi-user auth (E3)

`MCP_AUTH_MODE=mono|multi` (default `mono` = exactly today's behavior). In
`multi`, identity comes from the user store
(`~/.config/supreme-mcp-tools/users.json`, path override `MCP_USERS_STORE`):
per-user `mcp_key`s + roles + per-user `servers` reachability +
`masked_functions` (per-user deny-lists). Each tool's verifier map =
`{system key → admin username (current mono user)} ∪ {user keys}` (mtime-
cached, hot-reloads without restarts; `revoke_system_key` optional).
`IdentityGateMiddleware` filters `tools/list` and rejects `tools/call`
("Unknown tool" semantics); `mcp.access` lines append `user=<client_id>`.
The central API (8200) requires `MCP_MANAGEMENT_API_KEY` (P0); 81xx action
routes and `/admin/flush-sessions` require the admin role; mcp_ui logs in
against the store (ENV admin pair bootstraps the store admin once).
Plan: `plans/e3-multiuser-overhaul-2026-09-07.md`; tests:
`tests/test_e3_integration.py`, `tests/test_users_store.py`,
`tests/test_identity_middleware.py`.

### Function masks (server-enforced)

`disabled_tools` in `~/.config/supreme-mcp-tools/tools_config.json` (written by the management API `PUT /api/disabled-tools/...` and the mcp_ui Functions tab) is enforced at the tool-server boundary: every `<name>_fastmcp.py` calls `tools.shared.function_masks.apply_function_masks(mcp, TOOL_NAME)` after tool registration. A masked tool is disabled on the FastMCP instance (fastmcp native disable), so clients cannot see it in `tools/list` and direct calls fail with "Unknown tool". Since E1 (2026-09-07) mask changes apply to the RUNNING server too: the central disable/enable endpoints persist file-first, then push to the tool's FastMCP instance via its registry (`mcp_instance`, wired by `server_manager`); each 81xx mgmt server also exposes `POST /admin/function-masks` (`{"tool", "masked"}`). If the target server is down or pre-E1, the file still wins at its next start. Missing or corrupt config file means "no masks" — never a startup failure. Prompt-cache note: a runtime mask push mutates `tools/list` mid-conversation, which invalidates connected clients' provider prompt-prefix cache — prefer making mask changes between sessions when the toggle isn't urgent (per the MCP 2026-07-28 client best-practices guidance). Tests: `tests/test_function_masks.py`, `tests/test_e1_runtime_masks.py`.

### Side-effect imports

`memory_core.py` and `ragmcp_fastmcp.py` initialize backend connections (via the ABC factories) at import time. Tests that don't need these should import from dependency-free modules like `text_utils.py` instead.

### memorymcp module structure

The monolith was split into focused modules — all share one `FastMCP` instance from `memory_core.py`:
- `memory_core.py` — config, backend clients, `FastMCP` instance, utility functions
- `memory_tools.py` — CRUD tools (upsert, query, delete, etc.) — uses `vector_store` and `sql_store` from `memory_core`
- `memory_graph.py` — graph tools (edges, export, visualization)
- `memory_text.py` — text processing (textToGraph, textToSmartGraph)
- `text_utils.py` — pure functions with no FastMCP/Qdrant deps (safe for test imports)
- `memory_autouse.py` — registers `getMemoryAutousePolicy()` and `getMemoryCheatsheet()` tools, and patches `getMemorySystemPrompt()` to prepend an auto-use policy pointer

### memorymcp auto-use policy (reflex prompt)

memorymcp ships repo-local policy files that push the LLM to call memory tools by habit:

| File | Content |
|---|---|
| `tools/memorymcp/auto_use_policy.md` | Full reflex-use policy |
| `tools/memorymcp/auto_use_cheatsheet.md` | Short summary for tight context budgets |

The `getMemoryAutousePolicy()` and `getMemoryCheatsheet()` MCP tools read these files. The always-injected `getMemorySystemPrompt()` tool is patched at import time to prepend a pointer so the LLM discovers these tools on first session. If the files are unreadable, hard-coded inline fallbacks are returned.

Harness/client skills (e.g. `~/.agents/skills/memorymcp-autouse/`) are managed by the user and the harness, not by this MCP server. They can reference the MCP tools but the server does not depend on them.
To test: `python -m pytest tests/test_memory_autouse.py -v`

## Environment

- `.env` at project root is loaded at startup by all tools (via `dotenv`); the committed `.env.example` documents every key (CHANGE-ME placeholders) — `cp .env.example .env` on a fresh machine
- Auth defaults: `MCP_UI_USERNAME`/`MCP_UI_PASSWORD` (default admin/admin)
- `memorymcp` requires: `QDRANT_HOST`, `QDRANT_PORT` (defaults: qdrant:6333) OR `TURSO_DATABASE_URL`
- `memorymcp` optional: `POSTGRES_HOST` (or `TURSO_DATABASE_URL`) for SQL metadata/dedup
- `ragmcp` requires: `QDRANT_HOST` OR `TURSO_DATABASE_URL`
- `ragmcp` embedding config in `tools/ragmcp/config.json` under `embedding`
- All backends are auto-detected by priority chain: config.json > env vars > default

## Common pitfalls

- ZCode "Session not found" (-32600) on native tool calls = stale client transport after a server restart; reconnect does NOT fix it — restart the ZCode session. Full checklist: `zcode-mcp-recovery-playbook.md`. Never call `/admin/flush-sessions` while testing through ZCode (kills its sessions too)
- Don't use `localhost` in server URLs — use `127.0.0.1` to avoid IPv6 `::1` resolution
- `ScoredPoint.score` contract: ALWAYS similarity (higher = better). All impls must normalize; sort descending
- `iter_all` MUST stream (no full materialization) — backends yield one record at a time (R1, R15)
- The legacy `launchmcp.py` and the new `python -m launcher` have **different** flag sets. Use the legacy entry point when you need `--list-tools` / `--dry-run` / `--verbose`
- Single-instance rule for the management UI: only one `mcp_ui` process at a time. The user starts it with `startui` (`python -m mcp_ui.management_ui`, port 8400); agents running scratch instances for testing MUST stop them (verify `pgrep -af "mcp_[u]i"` and that 8400/8401 return 000) and may kill a forgotten `startui` when they need the port — with a heads-up
- The root `README.md` was refreshed 2026-09-02 (`3ff94c9`) and matches the current interface — still prefer `python -m launcher --help` / `python launchmcp.py --help` for ground truth
- `tools/memorymcp/POSTGRESQL.md` has been removed (superseded by `BACKENDS.md` covering all 7 backend combos)
