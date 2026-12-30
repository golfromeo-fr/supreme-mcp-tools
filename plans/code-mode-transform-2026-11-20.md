# Code Mode via fastmcp's native CodeMode transform — 2026-11-20

*Status: DRAFT — awaiting go/no-go. Prototype target: simplemcp, then memorymcp.*

## Context

The 2026-11-20 landscape analysis (Anthropic PTC / Goose Code Mode / Cloudflare
Code Mode / MCP 2026-07-28 / UTCP) identified server-side code mode as the one
genuinely new action for this repo. We live the problem it quantifies: clients
bind ~150 tool schemas across our 8 servers (memorymcp 24, databasemcp 20,
ragmcp 12, …) — the same 100K+-token class of context pressure Anthropic cites.

**Key discovery: we do not need to build this.** fastmcp ships a native
`CodeMode` server transform (since 3.1.0 — already present in our installed
4.0.0; verified by import). It is the Cloudflare pattern, framework-native:

```
BEFORE (schema-based):                    AFTER (code mode, opt-in per tool):

 client ──tools/list──► 24 schemas         client ──tools/list──► 3 meta-tools
 client ──tools/call──► tool A               search(query)      BM25 catalog lookup
 client ──tools/call──► tool B               get_schema(name)   parameter details
 client ──tools/call──► tool C               execute(code)      runs Python in Monty
 ...N round-trips, all defs in context         └─ generated script chains call_tool()
                                                  → inner calls hit OUR FastMCP
                                                    (same auth path as normal calls)
```

- Sandbox: `pydantic-monty` (the `fastmcp[code-mode]` extra) — the Monty option
  the MCP client-best-practices guide lists. Experimental, isolated, not `exec()`.
- Inner `call_tool()` goes through the FastMCP instance, so per-request auth
  still applies (docs claim; R1 below verifies it for OUR middleware stack).
- Upstream status: experimental — discovery tool signatures may evolve.

## Decision

Adopt the fastmcp transform; do NOT hand-roll a `run_code` meta-tool over our
UTCP HTTP routes. The UTCP dialect stays as-is (external direct-call surface,
proven 2026-11-04); code mode is a separate opt-in on the MCP surface.

## Design

### Opt-in wiring (single choke point)

All tools construct their instance via `create_fastmcp_server()` in
`tools/shared/server_factory.py` (three construction sites: mono, multi,
fallback). The flag mirrors the existing `"utcp"` / `"transport"` config-key
pattern:

```json
// tools/<name>/config.json
{ "code_mode": true }
```

Precedence: `CODE_MODE` env override (global, `0/1`) > config.json key >
default OFF. When ON, `create_fastmcp_server` passes
`transforms=[CodeMode(...)]` at construction (transforms are
constructor-time only — `fastmcp/server/server.py:296`, verified).

### Sandbox settings (non-default)

| Setting | Value | Why |
|---|---|---|
| `wall_clock_timeout_secs` | 120 | Docs warn the sandbox timers PAUSE while inner tool calls run — without this, a slow backend keeps `execute` open indefinitely |
| `max_tool_calls` | 50 (default) | ample for our catalogs |
| `max_feed_duration_secs` / `max_memory` | defaults (30 s / 100 MB) | fine for orchestration scripts |

### Dependency

`pydantic-monty>=1.1,<2` added to requirements.txt (what
`fastmcp[code-mode]` pulls). Missing package + `code_mode: true` = LOUD startup
failure for that tool (explicit config must not silently degrade — unlike the
masks convention, this is an opt-IN). Flag absent + package present = no effect.

## Integration risks (verification matrix — all must pass before rollout)

| # | Risk | Verify |
|---|---|---|
| R1 | **E3 IdentityGateMiddleware**: masked/hidden tools must not leak through `search`/`get_schema`, and inner `call_tool` on a denied tool must be rejected ("Unknown tool" semantics) | multi-mode live test: user with `masked_functions` calls `search` for a masked tool, then `execute` with a direct `call_tool` on it — both must fail |
| R2 | **Function masks (E1)**: fastmcp-disabled tools must be absent from code-mode discovery | disable a tool via mgmt API, confirm `search` can't find it |
| R3 | **Multi-transport surface**: transform applies at the FastMCP layer, so `/mcp`, `/mcp-stateless`, `/sse` AND the `/utcp` manual all see the meta-tools instead of the originals | decide: acceptable (uniform surface) or suppress code mode from the UTCP manual; document the outcome |
| R4 | **Audit**: `mcp.access` must show `execute` calls; inner calls should leave a trace (the "deterministic path" requirement from the analysis — model-written programs are harder to audit than fixed call sequences) | inspect log lines during a live `execute` |
| R5 | **`get_http_request` propagation**: 6 tool modules pull the request context for auth/logging; must still resolve when the tool runs inside `execute` | live call of one such tool through code mode |
| R6 | **Monty escape surface**: no network/filesystem from the sandbox by default (analysis: deny network, broker calls host-side — Monty brokers by design since only `call_tool` reaches out) | sandbox script attempts `import socket`/`open()` — must fail |

## Test plan

1. Unit: config-flag wiring (env > config > off), loud-failure path without
   pydantic-monty, transform passed only when enabled (`tests/test_code_mode.py`).
2. Live sweep per `.agents/skills/mcp-live-tool-test`: native `mcp__*` calls
   against a code-mode-enabled simplemcp — `search`, `get_schema`, `execute`
   chaining `double`+`square`.
3. R1–R6 matrix above (subprocess where the frozen-verifier global-state
   fragility applies).
4. Suite stays green with the flag OFF everywhere (default path untouched).

## Rollout

1. Prototype on **simplemcp** (4 tools, trivial catalog) — proves plumbing.
2. Enable on **memorymcp** (24 tools — biggest context win) after the matrix.
3. Per-tool opt-in thereafter; pod image refresh separately (grounds first,
   never rehearse on work/test pods).

## Relation to the fastmcp 4.2.3 upgrade (separate decision)

> **UPDATE 2026-12-03 (F31):** the 4.0.0→4.2.3 + mcp 2.0.0→2.3.0 bump described
> below as a future step has ALREADY landed in `requirements.txt` (validated
> 2026-11-21, suite green). The text below is historical; the prototype now runs
> on 4.2.3. `pydantic-monty` is still NOT a dependency — code mode remains opt-in
> and unimplemented.

Prototype runs on the current pins (fastmcp 4.0.0 + mcp 2.0.0 — CodeMode
verified present). fastmcp 4.2.3 (released 2026-11-20) requires mcp>=2.3.0;
4.1.7/4.1.8 backported ~70 fixes and 4.2.1 is an OAuth/JWT security patch
(low relevance — we auth with API keys). Recommendation: after the prototype
proves out, do the 4.0.0→4.2.3 + 2.0.0→2.3.0 bump as its own managed step
(fresh venv, full suite, live auth matrix — the fastmcp4 rollout playbook).
No MCP spec movement: 2026-07-28 is still current.

## Open questions

- OQ1: R3 outcome — uniform transformed surface across all four dialects, or
  keep `/utcp` serving the original catalog? (Leaning: uniform; the UTCP
  manual is generated from the same tool list and direct `/utcp/call/<tool>`
  routes would 404 for transformed-away tools — needs a live check.)
- OQ2: does `execute` respect per-user `servers` reachability in multi mode,
  or only `masked_functions`? (Subsumed by R1 test design.)
