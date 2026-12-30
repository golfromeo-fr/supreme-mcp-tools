# MCP + UTCP Launcher

> My need is being able to launch MCP server tools in a flexible manner depending on my current needs.

**One launcher, four client dialects on every tool**: MCP streamable **stateful** (`/mcp`, sessions + idle TTL), MCP **stateless** (`/mcp-stateless`, per-request fresh), legacy **SSE** (`/sse` + `/messages`), and **UTCP** (`GET /utcp` manual + plain-HTTP `POST /utcp/call/<tool>`) — all on the same port, selected by URL, nothing to configure.

**Status**: Tested as single user server (not yet tested as multi-user)

**Available Tools**: `databasemcp` `seekmcp` `simplemcp` `convertermcp` `ragmcp` `memorymcp`

A unified launcher system for running multiple MCP (Model Context Protocol) tools in a single Python process.
This reduces memory usage by approximately 50% compared to running each tool as a separate process.

There are two entry points: `python -m launcher` is the primary one; `python launchmcp.py` is the
legacy interface (still maintained, with extra flags like `--list-tools`, `--dry-run`, and `--verbose`
that the primary CLI doesn't expose).

---

## ✅ WORKING

| Tool | Port | Description |
|------|------|-------------|
| `databasemcp` | 8000 | Multi-database registry (Oracle / Postgres / libSQL): query, execute, schema, transactions, connection presets |
| `seekmcp` | 8001 | Web search (Brave Search, Google API), URL fetch, HTTP POST |
| `simplemcp` | 8002 | Simple test tools (double, square, greet, get_secret) |
| `convertermcp` | 8003 | Document conversion (DOCX to text, local path or URL) |
| `ragmcp` | 8004 | RAG-like codebase indexing using local or API embeddings |
| `memorymcp` | 8005 | Persistent memory store with knowledge graph and semantic search |

(`oraclemcp` was renamed to `databasemcp` on 2026-09-06; the `oraclemcp` directory no longer exists.)

---

## 📖 Example

```bash
# Terminal session
$ python launchmcp.py simplemcp
```

**Output:**
```
2026-02-24 02:05:29,013 - root - INFO - ============================================================
2026-02-24 02:05:29,013 - root - INFO - MCP Launcher Starting
2026-02-24 02:05:29,013 - root - INFO - ============================================================
2026-02-24 02:05:29,013 - root - INFO - Searching only in directories for requested tools: ['path/to/supreme-mcp-tools/tools/simplemcp']
2026-02-24 02:05:29,013 - launcher.tool_discovery - INFO - Searching for MCP tools in: path/to/supreme-mcp-tools/tools/simplemcp
2026-02-24 02:05:29,591 - simplemcp - INFO - Starting simplemcp FastMCP server (transport: streamable-http)
2026-02-24 02:05:29,592 - launcher.tool_discovery - INFO - Discovered tool: simplemcp from path/to/supreme-mcp-tools/tools/simplemcp/simplemcp_fastmcp.py
2026-02-24 02:05:29,592 - root - INFO - Discovered 1 MCP tools: ['simplemcp']
2026-02-24 02:05:29,592 - launcher.port_manager - INFO - Allocated port 8002 for tool simplemcp
2026-02-24 02:05:29,592 - root - INFO - Allocated ports: {'simplemcp': 8002}
2026-02-24 02:05:29,592 - root - INFO - Starting 1 servers...
2026-02-24 02:05:29,592 - launcher.server_manager - INFO - Starting server for simplemcp on port 8002
2026-02-24 02:05:29,592 - launcher.server_manager - INFO - Server for simplemcp starting on port 8002
2026-02-24 02:05:29,592 - root - INFO - Server for simplemcp started on port 8002
2026-02-24 02:05:29,592 - launcher.server_manager - INFO - Running server for simplemcp on port 8002
INFO:     Started server process [2850649]
INFO:     Waiting for application startup.
2026-02-24 02:05:29,606 - simplemcp_streamable - INFO - SimpleMCP8 Streamable HTTP server starting up...
2026-02-24 02:05:29,606 - root - INFO - Successfully started 1/1 servers

============================================================
MCP Launcher Running
============================================================
  simplemcp: http://0.0.0.0:8002
============================================================
Press Ctrl+C to stop all servers

INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8002 (Press CTRL+C to quit)
2026-02-24 02:05:29,702 - simplemcp_streamable - INFO - Processing JSON-RPC request: method=initialize, id=0
INFO:     127.0.0.1:35188 - "POST /mcp HTTP/1.1" 200 OK
2026-02-24 02:05:29,724 - simplemcp_streamable - INFO - Processing JSON-RPC request: method=notifications/initialized, id=None
INFO:     127.0.0.1:35192 - "POST /mcp HTTP/1.1" 200 OK
2026-02-24 02:05:29,733 - simplemcp_streamable - INFO - Processing JSON-RPC request: method=tools/list, id=1
INFO:     127.0.0.1:35188 - "POST /mcp HTTP/1.1" 200 OK
```

## Features

- **Memory Efficient**: Run multiple MCP tools in a single process using asyncio
- **Zero Modification**: Existing MCP tools work without any code changes
- **Automatic Discovery**: Automatically discover MCP tools from configured directories
- **Flexible Port Management**: Manual or automatic port allocation with conflict detection
- **CLI Interface**: Easy-to-use command-line interface
- **Error Handling**: Best-effort approach - continues with other tools if one fails
- **Comprehensive Logging**: Detailed logging for debugging and monitoring
- **Multi-User Mode** (E3): per-user MCP keys, server-enforced function masks, per-user data-plane grants, and an admin Users UI
- **Management UI**: NiceGUI dashboard (port 8400) for tool status, function masks, memory explorer, and user administration
- **Multi-Transport Serving**: every tool serves `/mcp` (streamable), `/mcp-stateless`, `/sse`, and UTCP (`GET /utcp` manual + plain-HTTP `POST /utcp/call/<tool>`) simultaneously

## Installation

### Prerequisites

- Python 3.11 or higher (fastmcp 4.2 / nicegui 4.2 / torch 2.16 require ≥3.11;
  `./startlauncher` auto-selects/creates a newer `.venv` if the active Python is
  older than `MIN_PYTHON` in `requirements_manager.py`)
- pip

### Install Dependencies

```bash
python3 requirements_manager.py install   # all manifests, one CPU-safe pip resolution
```

Use the manager rather than `pip install -r requirements.txt` alone: a root-only
install resolves torch from PyPI (CUDA wheels) because the CPU index line lives
in `tools/ragmcp/requirements.txt` and only applies when that manifest is part
of the same pip invocation. Both `install` and `sync` also run
`pip install --upgrade pip` first (best-effort). `./startlauncher` runs
`requirements_manager.py sync` automatically when a manifest changed.

## Quick Start

### Launch with the Primary Entry Point

```bash
python -m launcher --tools seekmcp,simplemcp    # start specific tools (comma-separated)
python -m launcher                             # start all discovered tools
python -m launcher --management-port 8200     # management API (started by default)
python -m launcher --no-management            # skip the central management server
python -m launcher --debug                    # DEBUG logging
```

The `python -m launcher` CLI takes a comma-separated `--tools` list; the legacy entry point below
takes tool names as positional arguments and has additional flags
(`--list-tools`, `--dry-run`, `--verbose`, `--no-sync-tools`, `--health-check-logs`, `--health-check-interval`).

### List Available Tools (legacy entry point)

```bash
python launchmcp.py --list-tools
```

### Launch Specific Tools

```bash
python launchmcp.py seekmcp databasemcp convertermcp ragmcp
```

### Launch All Discovered Tools

```bash
python launchmcp.py
```

### Use Custom Configuration

```bash
python launchmcp.py --config custom_config.json seekmcp databasemcp
```

### Verbose Mode

```bash
python launchmcp.py --verbose seekmcp databasemcp
```

### Dry Run (Preview Without Starting)

```bash
python launchmcp.py --dry-run seekmcp databasemcp
```

## Ports and Management

Port ranges and tool assignments live in `config/ports.json`:

| Range | Purpose |
|-------|---------|
| 8000-8099 | MCP tool endpoints (mcp) |
| 8100-8199 | Tool management servers (mgmt) |
| 8200-8299 | System (central management: 8200) |
| 8300-8399 | Metrics (metrics_server: 8300) |
| 8400-8499 | UI (management_ui: 8400) |

Tool ports: databasemcp 8000, seekmcp 8001, simplemcp 8002, convertermcp 8003, ragmcp 8004, memorymcp 8005.

The launcher starts the central management API (port 8200) by default — disable with `--no-management`.
The NiceGUI management UI is a separate process: `python -m mcp_ui` (port 8400; `startui` helper).

## Configuration

The launcher uses a JSON configuration file (`config/launcher_config.json` is the checked-in default;
pass a custom file with `--config`). Port ranges and tool→port assignments live in `config/ports.json`.
You can override configuration values using environment variables or CLI arguments.

Per-tool `tools/<name>/config.json` files are **gitignored runtime state** (they carry each tool's
real API key). The committed template is `tools/<name>/config.example.json`; the launcher copies it
to `config.json` on first boot — replace the `CHANGE-ME-` placeholder key (or set `<NAME>_API_KEY`)
before serving real clients.

### Configuration Options

```json
{
  "toolDirectories": [
    "/path/to/tools1",
    "/path/to/tools2"
  ],
  "portAllocation": {
    "mode": "manual",
    "basePort": 8000,
    "portRange": [8000, 9000],
    "ports": {
      "tool1": 8000,
      "tool2": 8001,
      "tool3": 8002
    }
  },
  "server": {
    "host": "0.0.0.0",
    "logLevel": "info"
  },
  "logging": {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": null
  },
  "errorHandling": {
    "continueOnError": true,
    "failFast": false
  }
}
```

### Configuration Details

#### `toolDirectories`
List of directories to search for MCP tools. Each directory is scanned for Python files that export the required MCP objects.

#### `portAllocation.mode`
- `"manual"`: Use port assignments from the `ports` dictionary
- `"auto"`: Automatically allocate ports starting from `basePort`

#### `portAllocation.ports`
Dictionary mapping tool names to port numbers (used in manual mode).

#### `server.host`
Host address for all servers (default: `"0.0.0.0"`).

#### `server.logLevel`
Log level for Uvicorn servers (debug, info, warning, error, critical).

#### `logging.level`
Log level for the launcher itself.

#### `logging.file`
Optional path to a log file. If `null`, logs to console only.

#### `errorHandling.continueOnError`
If `true`, the launcher continues with other tools if one fails. If `false`, it stops immediately on error.

#### `errorHandling.failFast`
If `true`, the launcher fails fast on the first error.

### Environment Variables

You can override configuration using environment variables:

- `LAUNCHER_TOOL_DIRECTORIES`: Comma-separated list of tool directories
- `LAUNCHER_PORT_MODE`: Port allocation mode (auto/manual)
- `LAUNCHER_BASE_PORT`: Base port for auto allocation
- `LAUNCHER_PORT_RANGE`: Port range (e.g., "8000,9000")
- `LAUNCHER_SERVER_HOST`: Server host address
- `LAUNCHER_LOG_LEVEL`: Server log level
- `LAUNCHER_LOGGING_LEVEL`: Launcher log level
- `LAUNCHER_CONTINUE_ON_ERROR`: Continue on error (true/false)
- `LAUNCHER_FAIL_FAST`: Fail fast on error (true/false)

Multi-user / auth / UI (loaded from the root `.env`):

- `MCP_AUTH_MODE`: `mono` (default — single system key per tool) or `multi` (per-user identities)
- `MCP_MANAGEMENT_API_KEY`: required bearer key for the central management API (port 8200)
- `MCP_UI_USERNAME` / `MCP_UI_PASSWORD`: management-UI admin bootstrap pair
- `MCP_UI_SECRET`: persistent NiceGUI session secret (logins survive restarts)
- `MCP_USERS_STORE`: optional alternate path for `users.json` (default `~/.config/supreme-mcp-tools/users.json`)
- `MCP_USERS_BACKEND`: `json` (default) or `db` — store users in the shared SQL backend
  (`POSTGRES_*` / `TURSO_DATABASE_URL`) in a single `mcp_users_store` document table;
  an existing `users.json` is imported once on first use, and any init failure falls
  back to the JSON file with a loud warning
- `MCP_USER_<NAME>_PASSWORD|KEY|ROLE|SERVERS|MASKED_FUNCTIONS|DB_PRESETS|RAG_COLLECTIONS`: declarative user seeding
- `DB_PRESET_<NN>` / `DB_PRESET_<NN>_NAME` / `DB_PRESET_<NN>_DESC` / `DB_PRESET_AUTOCONNECT`: databasemcp connection presets

Example:
```bash
export LAUNCHER_PORT_MODE=auto
export LAUNCHER_BASE_PORT=9000
python launchmcp.py seekmcp databasemcp
```

## CLI Arguments

Legacy entry point (`python launchmcp.py --help`):

```
usage: launchmcp.py [-h] [--config CONFIG] [--list-tools] [--verbose]
                    [--dry-run] [--host HOST]
                    [--log-level {debug,info,warning,error,critical}]
                    [--no-management] [--management-port MANAGEMENT_PORT]
                    [--no-sync-tools] [--transport {streamable-http,sse}]
                    [--health-check-logs {enable,disable,errors-only}]
                    [--health-check-interval HEALTH_CHECK_INTERVAL]
                    [tools ...]

Launch multiple MCP tools in a single process

positional arguments:
  tools                 Names of tools to launch (if not specified, launches
                        all discovered tools)

options:
  -h, --help            show this help message and exit
  --config CONFIG       Path to configuration file (default: config.json)
  --list-tools          List all available MCP tools and exit
  --verbose             Enable verbose logging
  --dry-run             Preview actions without actually starting servers
  --host HOST           Override server host address
  --log-level {debug,info,warning,error,critical}
                        Override log level
  --no-management       Disable the centralized management API server (enabled
                        by default, port from ports.json)
  --management-port MANAGEMENT_PORT
                        Port for the management server (default: from
                        ports.json)
  --no-sync-tools       Disable automatic tools config sync after server
                        startup
  --transport {streamable-http,sse}
                        Transport protocol for all tools (default: streamable-
                        http; sse is legacy compatibility for outdated
                        harnesses)
  --health-check-logs {enable,disable,errors-only}
                        Health check logging mode (default: enable)
  --health-check-interval HEALTH_CHECK_INTERVAL
                        Health check interval in seconds (default: 30)
```

Run `python -m launcher --help` for the primary entry point's flags
(`--tools`, `--tools-dir`, `--api-key`, `--debug`, ...).

## MCP Tool Requirements

For a Python module to be recognized as a valid MCP tool, place it at `tools/<name>/<name>_fastmcp.py`
(the launcher's discovery scans top-level files in each tool directory and derives the tool name from
the `_fastmcp` suffix). The module must export an `app` object — either a FastAPI app or (the
standard path) a Starlette app built via the shared server factory:

```python
from tools.shared.server_factory import create_fastmcp_server, get_transport_app

mcp = create_fastmcp_server("my_tool")   # registers @mcp.tool() functions
app = get_transport_app(mcp)             # multi-transport app (default)
```

By default the app serves every client dialect simultaneously from one FastMCP instance —
`/mcp` (streamable HTTP, stateful), `/mcp-stateless` (streamable HTTP, stateless),
`/sse` + `/messages` (legacy SSE), and UTCP — `GET /utcp` serves a UTCP manual and
`POST /utcp/call/<tool>` executes tools as plain HTTP/JSON (same auth, same port;
suppress with the global `MCP_DISABLE_UTCP_ENDPOINT=1` or per tool via `"utcp": false` in config.json).
Client selection is by URL, nothing to configure.
Single-transport pinning remains available as an escape hatch via `--transport`,
the `MCP_TRANSPORT` env var, or the `"transport"` key in `tools/<name>/config.json`.

## Available MCP Tools

The launcher currently ships the following six MCP tools:

### seekmcp (Port 8001)
A web search and URL fetch MCP server that provides:
- **brave_search_web**: Enhanced web search using Brave Search with language support and metadata
- **brave_search_api**: Enhanced web search using Brave Search API with structured results
- **google_search_api**: Google Search API using SerpAPI with comprehensive results
- **fetch_url**: Enhanced web reader that fetches and processes web content with pagination, caching, and content filtering
- **post_url**: HTTP POST request tool for sending data to URLs with JSON payload support

**Documentation**: [`tools/seekmcp/README.md`](tools/seekmcp/README.md)

### databasemcp (Port 8000)
A multi-database connection-registry MCP server (Oracle, Postgres, libSQL/SQLite) that provides:
- **connect_database / use_database / list_connections / disconnect_database**: named connection registry (first connection becomes active)
- **query / execute_sql**: read-only queries and DML/DDL, with row limits and timing
- **get_schemas / list_tables / explain_plan**: schema introspection and query plans
- **begin_transaction / commit_transaction / rollback_transaction**: interactive transactions with idle reaping
- **connect_preset / list_presets**: `.env`-defined connection presets (`DB_PRESET_<NN>`), grantable per user
- **get_proc_rules / get_sql_optimization_rules / get_valid_languages**: user-local rules references
- **optimize_sql_with_ai**: AI-assisted SQL optimization using `AI_BASE_URL`/`AI_MODEL` with live schema context

Per-user E3.5 grants: preset access is deny-by-default for non-admins and grantable in the Users UI; destructive
functions (`execute_sql`, `connect_database`, `disconnect_database`) are pre-masked for `role=user` accounts.

**Documentation**: [`tools/databasemcp/SKILL.md`](tools/databasemcp/SKILL.md)

### convertermcp (Port 8003)
A document conversion MCP server that provides:
- **convert_docx_to_text**: Convert Microsoft Word documents (.docx) to plain text, from a local path or an HTTP(S) URL, with optional output file
- Path security via configurable allowed root directories (`allowed_roots` in `tools/convertermcp/config.json`)
- Size limits (`max_docx_size_mb`) and header pass-through for authenticated URLs

### ragmcp (Port 8004)
A RAG (Retrieval-Augmented Generation) and Code Indexing MCP server that provides:
- **search**: Unified code search with automatic detection of collection capabilities (dense/sparse/hybrid)
- **search_code**: Semantic search using vector embeddings with natural language queries
- **search_code_sparse**: BM25-style lexical search for exact identifiers, table names, and function names
- **get_copilot_context**: Copilot context injection for GitHub Copilot integration
- **index_code**: Index code files into Qdrant for semantic search
- **start_indexing**: Background indexing of code files into Qdrant vector database
- **stop_indexing**: Stop a running background indexing job
- **check_indexing_progress**: Check indexing status and statistics
- **clear_index**: Clear indexed code collections
- **list_collections**: List all collections with statistics

**Documentation**: [`tools/ragmcp/README.md`](tools/ragmcp/README.md)

### memorymcp (Port 8005)
A persistent memory MCP server that provides:
- **upsertMemory / queryMemory / getMemory / deleteMemory**: Store and retrieve memories with semantic search, recency weighting, and PII redaction
- **listMemories / listMemoryTypes**: Paged browse and type inventory over the vector store (no embedding, no usage side effects)
- **textToGraph / textToSmartGraph**: Convert structured text into LLM-friendly knowledge graphs
- **createMemoryEdge / getMemoryGraph / exportGraphAsMarkdown / memoryTypeChart**: Knowledge-graph linking, neighborhood queries, export, and visualization
- **getMetaDecisions / mergeDuplicates / decayOrExpire**: Curated architectural-decision lookup, dedup, and TTL cleanup
- **attachProvenance / auditTrail**: Provenance capture and per-memory audit history
- **redactSensitive / getMemoryMetrics / reindexMemory**: Standalone redaction, store metrics, and re-embedding
- **onAgentAction**: Record an agent action against the memory store
- **getMemoryAutousePolicy / getMemoryCheatsheet / getMemorySystemPrompt**: Reflex-use policy and discovery prompts
- Pluggable SQL + vector storage backends (Postgres, Turso/libSQL, Qdrant, pgvector)

**Documentation**: [`tools/memorymcp/BACKENDS.md`](tools/memorymcp/BACKENDS.md) (backend architecture and migration)

## Usage Examples

### Example 1: Launch All Tools

```bash
python launchmcp.py databasemcp seekmcp simplemcp convertermcp ragmcp memorymcp
```

Or with the primary entry point, just run `python -m launcher` (no args = all discovered tools).

Output:
```
============================================================
MCP Launcher Running
============================================================
  databasemcp: http://0.0.0.0:8000
  seekmcp: http://0.0.0.0:8001
  simplemcp: http://0.0.0.0:8002
  convertermcp: http://0.0.0.0:8003
  ragmcp: http://0.0.0.0:8004
  memorymcp: http://0.0.0.0:8005
============================================================
Press Ctrl+C to stop all servers
```

### Example 2: Launch Specific Tools

```bash
python launchmcp.py seekmcp databasemcp
```

Output:
```
============================================================
MCP Launcher Running
============================================================
  seekmcp: http://0.0.0.0:8001
  databasemcp: http://0.0.0.0:8000
============================================================
Press Ctrl+C to stop all servers
```

### Example 3: Auto Port Allocation

Configure `config.json` with:
```json
{
  "portAllocation": {
    "mode": "auto",
    "basePort": 8000,
    "portRange": [8000, 9000]
  }
}
```

Then run:
```bash
python launchmcp.py seekmcp databasemcp convertermcp ragmcp
```

The launcher will automatically allocate ports 8000, 8001, 8003, 8004.

By default (no custom config), tool ports come from the fixed assignments in `config/ports.json`.

### Example 4: Custom Host and Log Level

```bash
python launchmcp.py --host 127.0.0.1 --log-level debug seekmcp
```

## Multi-User Mode (E3)

Set `MCP_AUTH_MODE=multi` to enable per-user identities. In `mono` mode (default)
every tool accepts only its system key — exactly the pre-E3 behavior.

- **User store**: `~/.config/supreme-mcp-tools/users.json` (override with `MCP_USERS_STORE`).
  Accounts carry role, enabled flag, per-server reach, per-server function masks, and
  data-plane grants (databasemcp presets, ragmcp collections).
- **Per-user MCP keys**: each user gets a personal bearer key; tools resolve the caller
  per request (no cached identities). Rotation takes effect immediately; disable/enable
  and mask edits apply on the next call. The first-imported tool's auth mode is env-order
  sensitive — the launcher loads the root `.env` before any tool import.
- **Function masks**: masked functions are invisible in `tools/list` and rejected as
  unknown on call. Admins manage global masks (Functions tab); `role=user` accounts get
  a destructive-tool mask profile by default (delete/decay/merge on memorymcp, indexing
  controls on ragmcp, execute/connect/disconnect on databasemcp).
- **Per-user reach in the UI**: the management-UI sidebar lists only the servers a
  session's account is granted (admins see everything); enforcement stays server-side.
- **Per-user data plane (E3.5)**: memorymcp stamps an `owner` on upserts and scopes
  queries/lists to the caller (admins see all); ragmcp gates collections per user;
  databasemcp denies ungranted presets per call.
- **Admin Users UI**: the `Users` entry in the management UI (admins only, `multi` mode
  only) — create users (shows the MCP key once), rotate keys, set passwords,
  enable/disable, delete, and an Edit-access dialog with per-server function pickers
  and data-plane grant checkboxes.
- **Central API (multi-admin)**: port 8200 accepts `MCP_MANAGEMENT_API_KEY`
  (break-glass, attributed `system`) or any **enabled admin's** MCP key — per-admin,
  revocable, audit-logged (`central.access user=<admin>`). Non-admin keys are rejected.

## Monitoring

The launcher includes a built-in monitoring system for collecting metrics.

### Enable Monitoring

A `config/monitoring_config.json` is already checked in with monitoring enabled. To customize it:

1. Copy the example config (if starting fresh):
   ```bash
   cp config/monitoring_config.example.json config/monitoring_config.json
   ```
2. Edit `config/monitoring_config.json` and set `"enabled": true`

### Available Metrics

- **Request metrics**: HTTP request count, duration, status codes
- **Tool execution metrics**: Tool call count, success/error rates, duration
- **Server metrics**: Server health and uptime

### Metrics Endpoints

**Not yet implemented.** The port corridor reserves 8300 for a metrics server
(`ports.json` → `reserved.metrics_server`) and `config/monitoring_config.json` ships with
`"enabled": true`, and `launcher/monitoring/fef_metrics.py` provides the `FEFMetrics` collector.
But no metrics *server* is started, and no `/metrics`, `/metrics/health`, or `/metrics/stats`
routes exist in the tree yet. Treat 8300 as reserved, not live.

### Configuration

See [`config/monitoring_config.example.json`](config/monitoring_config.example.json) for all available options.

## Troubleshooting

### Port Already in Use

If you see a port conflict error:
1. Check which process is using the port: `lsof -i :8000`
2. Kill the process or use a different port
3. Or configure the launcher to use a different port range

### Tool Not Found

If a tool is not discovered:
1. Verify the tool directory is in `toolDirectories`
2. Check that the tool exports an `app` object (see MCP Tool Requirements above)
3. Use `--list-tools` to see all discovered tools

### Import Errors

If you see import errors:
1. Ensure all dependencies are installed: `python3 requirements_manager.py install`
2. Check that tool-specific dependencies are installed
3. Verify Python version compatibility (3.11+)

### Server Fails to Start

If a server fails to start:
1. Check the logs for detailed error messages
2. Verify the tool's configuration is correct
3. Ensure the tool's dependencies are met
4. Try running the tool standalone to isolate the issue

## Architecture

The launcher consists of the following components:

- **Tool Discovery**: Scans directories and loads MCP tool modules
- **Port Manager**: Allocates and manages ports for each tool
- **Server Manager**: Manages lifecycle of Uvicorn servers
- **Configuration**: Loads and validates configuration
- **Error Handling**: Provides custom exceptions and error recovery

For detailed architecture information, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Memory Efficiency

Running multiple MCP tools in a single process provides significant memory savings:

| Scenario | Separate Processes | Unified Launcher | Savings |
|----------|-------------------|------------------|---------|
| 3 Tools  | ~300 MB           | ~150 MB          | ~50%    |
| 5 Tools  | ~500 MB           | ~200 MB          | ~60%    |
| 10 Tools | ~1000 MB          | ~350 MB          | ~65%    |

## Contributing

To add a new MCP tool:

1. Create your tool following the MCP tool pattern (see MCP Tool Requirements above)
2. Export an `app` built via `create_fastmcp_server()` + `get_transport_app()`
3. Place it at `tools/<name>/<name>_fastmcp.py` (the `_fastmcp` suffix is what discovery looks for)
4. Run `python launchmcp.py --list-tools` to verify discovery
5. Launch with `python -m launcher --tools your_tool_name` (or `python launchmcp.py your_tool_name`)

## License

This project is part of the MCP tools ecosystem.

## Support

For issues, questions, or contributions, please refer to the MCP documentation.
