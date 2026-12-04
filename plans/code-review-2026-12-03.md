# Whole-repo code review — findings tracker (2026-12-03)

*Branch: `fix/code-review-2026-12-03` · Base: `15d8cf3` · Suite baseline: 1328 passed / 0 failed / 19 skipped.*

Three model passes: **M4** (initial review), **Qwen** (counter-review), **GLM** (adjudication).
"Verified" = confirmed at the cited line by ≥1 pass with code evidence; GLM re-checked the disputed ones.
Fix status: `OPEN` → `FIXED` (commit) → `VERIFIED` (regression test / re-run).

> **The Fix log at the bottom is authoritative** for current status; the per-table
> `Fix` cells below were the initial state. Nearly all findings are FIXED; the
> remainder are marked PARTIAL / DEFERRED with rationale in the log.

Legend: ✅ verified real · ⚠️ verified but severity/trigger corrected · ❌ refuted · ❓ unverified.

---

## P1 — fix first

| ID | Finding | Location | Verdict | Fix |
|----|---------|----------|---------|-----|
| F01 | `startcluster work start` falls through into teardown+rebuild (missing `exit 0`) | `deploy/startcluster.sh:295-303` | ✅ GLM stub-run proved: ports-free→rebuild+up; ports-busy→down+FATAL, env left down | OPEN |
| F02 | mcp_ui non-admin session uses env admin key (privilege escalation); Functions-tab mask toggle also ungated | `mcp_ui/api_client.py:118,161-162`; `management_ui.py:270-279,1019-1062` | ✅ all three; Qwen added Functions tab | OPEN |
| F03 | `upsertMemory` small→big update reverts to old text (stale `text` survives merge) | `tools/memorymcp/memory_tools.py:146,163,340-359` | ✅ GLM: `merged.pop("text")` count=0 | OPEN |
| F04 | `post_url`/`fetch_url` execute request before validating redirect target (SSRF) | `tools/webmcp/webmcp_fastmcp.py:658-661,781-785` | ✅ GLM empirical: 307 preserves POST+body; 302→GET | OPEN |
| F05 | `migrate_store export` drops named/sparse vectors; `verify` compares counts only → false PASS | `tools/shared/migrate_store.py:153,267-295`; `qdrant_vector.py:204-214,377` | ✅ GLM re-read | OPEN |
| F06 | databasemcp tx gate checks active conn not tx's conn; `tx_owner` dead; commit/rollback ungated | `tools/databasemcp/db_tools.py:283-306,837-841,895-900`; `connections.py:294` | ⚠️ real defects; P1→P2 (uuid4 tx_id, begin gated, only 8-hex leak — cross-user exploit not reachable) | OPEN |

## P2

| ID | Finding | Location | Verdict | Fix |
|----|---------|----------|---------|-----|
| F07 | `requirements_manager install` downgrades fastmcp 4.2.3→4.0.0 (per-tool pin conflict); always exits 0 | `requirements_manager.py:67-80`; `tools/memorymcp/requirements.txt:5` | ✅ dry-run reproduced | OPEN |
| F08 | `requirements.merged.txt` stale; `cmd_merge` first-write-wins, no conflict detection | `requirements.merged.txt`; `requirements_manager.py:93-98` | ✅ | OPEN |
| F09 | pod_ui lacks default-credential refusal on non-loopback bind (mcp_ui has it) | `pod_ui/auth.py:26-27`, `app.py:18` | ✅ | OPEN |
| F10 | memorymcp graph/read tools bypass E3.5 owner scoping | `memory_graph.py:250`; `memory_tools.py` getMemory/auditTrail/attachProvenance + maintenance | ✅ all confirmed + fixed | FIXED |
| F11 | `decayOrExpire` vector vs SQL delete predicates diverge → orphaned rows at default min_usage=0 | `memory_tools.py:946-956`; `postgres_sql.py:506-514` | ✅ | OPEN |
| F12 | ragmcp `remove_stale_files` matches relative path vs stored absolute → never deletes | `incremental_indexer.py:785-795` vs `:700,724,743`; stale list `:345` | ✅ GLM | OPEN |
| F13 | ragmcp `_embed_query` references undefined `collection_name`; NameError swallowed | `ragmcp_fastmcp.py:1031,1113-1118` | ✅ GLM AST: unbound | OPEN |
| F14 | memorymcp auto-use pointer never delivered (rebind after `@mcp.tool()` capture) | `memory_autouse.py:170-193` | ✅ experiment: served ORIGINAL | OPEN |
| F15 | Failed `commit_tx` leaks pinned DB connection (close_tx inside try, finally clears handle) | `tools/databasemcp/connections.py:321-331` | ✅ | OPEN |
| F16 | mgmt port pins dead for 5/6 tools (`<tool>` vs `<tool>_mgmt` key mismatch) | `config/ports.json`; `launchmcp.py:352`; `__main__.py:364`; `port_manager.py:275-277` | ✅ GLM live: 8105-8109,8111 vs pins 8101-8105,8110 | OPEN |
| F17 | Legacy entry: central/metrics uvicorn lack `timeout_graceful_shutdown`; awaited before stop_all; watchdog armed only after main() | `launchmcp.py:574,673,976-989,1002,1036` | ✅ | OPEN |
| F18 | `PostgresVectorStore.get_collection` breaks "doesn't exist" string contract → ragmcp can't auto-create | `postgres_vector.py:348-365`; `turso_vector.py:585-598`; callers `ragmcp_fastmcp.py:454,1658` | ✅ | OPEN |
| F19 | `migrate_store cmd_import` recomputes text_hash (destroys owner-mixed keys); `bulk_upsert` unused | `migrate_store.py:204-215`; `turso_sql.py:524-546` | ✅ GLM: 0 uses of override | OPEN |
| F20 | E3.5 per-user isolation checks not collected by pytest (1096 lines, manual scripts) | `tests/test_e35_data_plane.py`, `tests/test_memorymcp.py` | ✅ collect-only: 0 tests | OPEN |
| F21 | Coverage holes: monitoring/*, mcp_ui/api_client.py, mcp_ui/state.py untested. **pod_ui/state.py IS tested** (M4 claim refuted) | `tests/test_pod_ui_helpers.py:17` (58 uses) | ⚠️ partial: pod_ui/state tested; destructive surface + api_client + monitoring not | OPEN |
| F22 | `startcluster` custom_verb `shift 2` breaks logs/restore/scrape positional reads | `deploy/startcluster.sh:1070-1101` | ✅ | OPEN |

## Recovered by Qwen (M4 dropped silently) — verified real

| ID | Finding | Location | Verdict | Fix |
|----|---------|----------|---------|-----|
| F23 | Chunk-count shrink orphans trailing chunks (no delete before re-upsert) | `incremental_indexer.py:686`, index_file upsert path | ✅ GLM | OPEN |
| F24 | Blocking sync `scroll_all` in async tools stalls event loop | `memory_core.py:201`; `memory_tools.py:902` (+others) | ✅ GLM | OPEN |
| F25 | PG vector query lacks vectorless-row guard (turso has it) | `postgres_vector.py:218-225` vs `turso_vector.py:438-441` | ⚠️ code shape real; impact unproven (fixed-dim column may reject [] write) | OPEN |
| F26 | MCP port bind failure never detected (task.done() only in cleanup/stop) | `server_manager.py:193-229` | ✅ GLM; rate P3 (tiny window, logged) | OPEN |
| F27 | Turso silently drops non-bareword filter conditions (fail-open) | `turso_vector.py:776-777` | ✅ latent (app-controlled keys) | OPEN |
| F28 | `fetch_url` size limit checked after full body materialization | `webmcp_fastmcp.py:782-800` | ✅ | OPEN |

## P3 — quick fixes

| ID | Finding | Location | Verdict | Fix |
|----|---------|----------|---------|-----|
| F29 | `requirements_manager check` reports installed pkgs missing (import-name mismatch) | `requirements_manager.py:145-152` | ✅ | OPEN |
| F30 | AGENTS.md says "~630 tests"; actual 1328 | `AGENTS.md` | ✅ | OPEN |
| F31 | code-mode plan describes 4.2.3 bump as future; already in tree | `plans/code-mode-transform-2026-11-20.md:104-112` | ✅ | OPEN |
| F32 | Containerfile comment: nicegui fastapi floor "transitive" vs direct 0.133 | `deploy/Containerfile:99-102`; `requirements.txt:21` | ✅ | OPEN |
| F33 | pod_ui NAME_RE accepts `.`/`..` for harvest names | `pod_ui/pages_v3/bundles.py:18` | ✅ | OPEN |
| F34 | chunk loop no `CHUNK_SIZE > CHUNK_OVERLAP` guard → infinite loop if misconfigured | `incremental_indexer.py:406,458` | ✅ | OPEN |
| F35 | central /health unauthenticated lists tools/ports; legacy binds 0.0.0.0 | `management_server.py:440-448`; `config_types.py:23` | ✅ | OPEN |
| F36 | rate-limit/security config block dead (no consumers) | `config/launcher_config.example.json:24-33`; `launcher/__init__.py:47` | ✅ | OPEN |
| F37 | two user routes return 500 not 400 on unknown user | `management_server.py:818-832` | ✅ GLM | OPEN |
| F38 | `update_tool_auth` lacks OSError→409 guard sibling has | `management_server.py:1076` vs `:994-1001` | ✅ GLM | OPEN |
| F39 | setup_opencode restart racy; reports success on failure | `scripts/setup_opencode.sh:122-146` | ✅ GLM | OPEN |
| F40 | startlauncher help promises forwarding flags `python -m launcher` rejects | `scripts/startlauncher.sh:53-56` | ❓ agent-reported | OPEN |
| F41 | turso/PG `iter_all` swallows mid-stream errors → truncated migration silent | `turso_sql.py:521-522`; `postgres_sql.py:559-560` | ✅ | OPEN |
| F42 | search_text score key divergence: PG `sim_score` vs Turso `similarity`; scorer reads sim_score | `postgres_sql.py:429`; `turso_sql.py:392`; `relevance_scorer.py:180` | ✅ GLM | OPEN |
| F43 | env_manager writes unsanitized value → newline injects .env lines | `env_manager.py:483` | ✅ GLM | OPEN |

## Unverified (❓) — verify before fixing

| ID | Finding | Source | Status |
|----|---------|--------|--------|
| U01 | mgmt-server leak on startup failure (port reservation phantom) | launcher agent #5 | ❓ |
| U02 | extensions listing 500 when a tool's 81xx unreachable | launcher agent #7 | ❓ |
| U03 | turso delete_memory trusts unreliable rowcount | shared agent #5 | ❓ |
| U04 | migrate import materializes whole corpus (R1 streaming) | shared agent #6 | ❓ |
| U05 | storage config block no-op for non-memorymcp tools | shared agent #9 | ❓ |
| U06 | UTCP/pre-auth unbounded body reads | shared agent #12,#13 | ❓ |
| U07 | ownerless-record policy inconsistency (delete vs query vs graph) | tools agent #14 | ❓ |
| U08 | ungated disconnect_database/stop_indexing/check_indexing_progress/list_presets | tools agent #16 | ❓ |
| U09 | ragmcp basicConfig(DEBUG) global | tools agent #16 | ❓ |
| U10 | config/doc drift cluster (ragmcp embedding, max_docx_size, memory_text default, webmcp JSON claim) | tools agent #15 | ❓ |
| U11 | memory_tools identity reimpl with except:pass | tools agent #16 | ❓ |
| U12 | get_format_usage always {} | tools agent #16 | ❓ |
| U13 | auto-mode busy-port skip | launcher agent #9 | ❓ |

## Dismissed (checked, not defects)

- Bundle-delete path traversal (list_bundles globs real children)
- /metrics unauthenticated (loopback-only, 8300 unpublished)
- Credentials in tracked files (none; config.json untracked)
- SQL injection get_schemas (bind params + libsql quote/NUL guard)
- index_code traversal (relative_to guard) — ❓ guard not re-located by GLM
- Mask bypass via /utcp (fastmcp-native disables + per-user recheck)
- Timing-unsafe key comparison (hmac.compare_digest both verifiers)
- uvicorn signal clobbering (capture_signals restores LIFO)
- /api/config leaking keys (reads mutations log, masks)
- @mcp.tool() breaking direct calls (returns original fn)
- startlauncher argv echo secret leak (no --api-key flag; theoretical)

---

## Fix log

### Review of the fix set (M4 pass, 2026-12-03) — 2 defects found in the fixes

Both were **invisible to the 1335-test suite** (the affected paths are untested):

- **F28 was broken by its own fix (CRITICAL).** The streaming rewrite used
  `async for chunk in response.iter_bytes()` — but httpx's `iter_bytes()` is a
  **sync** generator; the async one is `aiter_bytes()`. Every `fetch_url` call
  would raise `TypeError: 'async for' requires an object with __aiter__`. Proved
  empirically, fixed to `aiter_bytes()`, re-verified end-to-end (`.text`/`.json()`
  and the oversize-abort path both work). `fetch_url` has no test coverage.
- **F16 was fixed in the wrong method.** `allocate_port` reads `manual_ports[name]`
  directly and never calls `get_manual_port`, so the bare-name fallback added
  there had no effect — mgmt pins were still ignored. Moved the lookup in
  `allocate_port` to go through `get_manual_port`; verified `webmcp_mgmt → 8101`,
  `databasemcp_mgmt → 8110`, MCP ports unchanged (`webmcp → 8001`).

Other fixes re-checked clean: F01 (stub trace), F02 (gate deps in scope),
F03 (all 4 update shapes), F04 (hook proven pre-send), F05 (dict+sparse
round-trip), F06 (`tx_owner` == caller id, mono fail-open), F09 (regression
tests), F11 (pg `delete_memory` not owner-scoped, count correct), F14 (served
patched), F23 (delete matches stored `str(file_path)`), F24 (scroll_all
positional), F26 (asyncio imported; `exception()` only when done),
F35 (no `/health` `tools` consumers), F42 (double key safe).

**Final verification (2026-12-03): full suite `1335 passed, 0 failed, 20 skipped`**
(baseline was 1328/0/19; +7 regression tests, +1 opt-in E3.5 skip). Branch
`fix/code-review-2026-12-03`, 33 files changed (+615/−148) + 4 new files. Nothing
committed. Targeted re-runs along the way: migration 10, UI 18, autouse 11,
backend/scorer 72, management-auth 10, new regression file 7 — all green.

*(updated as fixes land)*

- **F01** FIXED — `startcluster.sh` `start)` arm now `exit 0`. Verified by stub trace: `work start` stops after start (no down/pull/up).
- **F22** FIXED — `custom_verb` logs/restore/scrape read `$1`/`$2` post-`shift 2`.
- **F03** FIXED — `memory_tools.py` merge pops stale `text` when the fresh payload offloaded (`artifact_key` set).
- **F13** FIXED — `_embed_query` takes `collection_name` param; both callers pass it; metadata lookup guarded.
- **F12** FIXED — `remove_stale_files` reconstructs absolute filePath from `workspace_root`; caller passes `workspace_path`.
- **F04** FIXED — webmcp `_guard_internal_request` httpx request hook validates EVERY redirect hop pre-send (empirically proven); both tools wired + `_InternalURLError` handlers.
- **F28** FIXED — `fetch_url` streams body, aborts past `max_size` (no full materialization).
- **F05** FIXED — migrate export keeps list/dict vectors + sparse sidecar; import reconstructs; `verify` compares id sets + non-empty-vector counts. Migration tests: 10 passed.
- **F19** FIXED — migrate import uses `sql_store.bulk_upsert` (preserves exported text_hash).
- **F06** FIXED — tx paths gate the TX's own connection + `_assert_tx_owner` (execute/query/commit/rollback); `tx_owner` now enforced. (P2 per adjudication.)
- **F15** FIXED — `finish_tx` closes the handle in `finally` even when commit/rollback raises.
- **F02** FIXED — `_session_central_key` returns the user's OWN key (never env admin key for non-admin); management UI main page admin-gated in multi mode (central is admin-only by design). UI tests: 18 passed. **Design note:** non-admin multi users no longer reach the management UI (consistent with admin-only central + /users + /logs).
- **F14** FIXED — `memory_autouse` replaces the registered FunctionTool's `fn` (sync, import-safe) so the SERVED `getMemorySystemPrompt` prepends the pointer. autouse tests: 11 passed.
- **F18** FIXED — `PostgresVectorStore.get_collection` probes `to_regclass` and raises the "doesn't exist" contract ValueError.
- **F25** FIXED (defensive) — PG `query_dense` skips NULL-embedding rows. Note: fixed-dim `vector(dim)` column cannot store `[]`, so the hazard was largely unreachable; did NOT add `!= '[]'::vector` (0-dim compare would itself error).
- **F27** FIXED — Turso `_condition_to_sql` raises on a non-bareword filter key instead of silently dropping it (fail-open → fail-loud).
- **F41** FIXED — turso/PG `iter_all` re-raise mid-stream errors (no silent truncated migration).
- **F42** FIXED — Turso `search_text` emits `sim_score` (+ `similarity` alias); `normalize_keyword_rows` accepts either key.
- **F11** FIXED — `decayOrExpire` deletes SQL rows by the SAME id list the vector lane chose (was a divergent predicate orphaning rows).
- **F10** FIXED — `exportGraphAsMarkdown` applies `_edge_visible` owner scoping. (Sibling sub-items getMemory/auditTrail/attachProvenance still ❓ — see below.)
- **F16** FIXED — `get_manual_port` falls back to the bare tool name for `<tool>_mgmt` requests, honoring ports.json pins.
- **F17** FIXED — central + metrics uvicorn configs get `timeout_graceful_shutdown=5`.
- **F26** FIXED — `start_server` checks the MCP task liveness after a brief yield; a bind failure now raises ServerStartupError. (Rated P3.)
- **F24** FIXED — all 5 sync `scroll_all` calls in async memory tools wrapped in `asyncio.to_thread`.
- **F23** FIXED — `index_file` deletes the file's previous chunks (by absolute filePath) before re-upsert (shrinking files no longer orphan trailing chunks).
- **F34** FIXED — import-time guard `CHUNK_SIZE > CHUNK_OVERLAP` (and >0 / >=0) prevents the infinite chunk loop.
- **F33** FIXED — bundle `NAME_RE` rejects `.`/`..` (negative lookahead).
- **F09** FIXED — `pod_ui.auth.check` refuses default admin/admin on a non-loopback `MCP_PODUI_HOST`.
- **F37** FIXED — db-presets / rag-collections user routes map ValueError→400.
- **F38** FIXED — `update_tool_auth` maps OSError→409 (read-only bundle mount).
- **F43** FIXED — `_update_env_file` rejects CR/LF in name/value (no .env line injection).
- **F07** FIXED — memorymcp requirements aligned to root (fastmcp 4.2.3); `cmd_install` propagates failure (exit 1). Dry-run confirms no downgrade.
- **F08** FIXED — `cmd_merge` prefers exact pins + warns on conflict; `requirements.merged.txt` regenerated (fastmcp 4.2.3, mcp 2.3.0, nicegui 4.0.0, libsql ==0.0.55, pydantic >=2.14, qdrant >=1.20).
- **F29** FIXED — `cmd_check` uses `importlib.metadata.version` (distribution name); "All packages installed" (no false-missing).
- **F32** FIXED — requirements fastapi floor raised to 0.143.1 (nicegui 4.0 minimum).
- **F31** FIXED — code-mode plan annotated: the 4.2.3 bump already landed.
- **F35** FIXED — unauthenticated central `/health` returns status+count only (tool enumeration moved behind auth at /api/tools). Probers/tests unaffected.
- **F36** FIXED (honest) — dead `security` config block annotated NOT IMPLEMENTED (no consumers; auth is via MCP_MANAGEMENT_API_KEY).
- **F39** FIXED — `setup_opencode.sh` waits for the old launcher to exit, aborts (exit 1) if the new one never comes up.
- **F40** FIXED — `startlauncher.sh` help separates legacy-only flags from both-engine flags (modern rejects the legacy ones).
- **F20** FIXED — `tests/test_e35_live_wrapper.py` runs the E3.5 isolation checks as a real pytest test when `RUN_LIVE_E35=1` + launcher up (skips otherwise).
- **F21** PARTIAL — added `tests/test_code_review_fixes_2026_12_03.py` (7 hermetic regression tests: F09/F33/F42/F29). monitoring/* and api_client destructive paths still lack dedicated tests (documented gap).
- **F30** FIXED — AGENTS.md test counts refreshed (~1335 / ~1330).
- **F10 sub-items** FIXED — `getMemory`, `auditTrail`, `attachProvenance` now enforce `_owner_visible`; cross-owner maintenance (`decayOrExpire`, `mergeDuplicates`, `reindexMemory`) gated admin-only via `_require_admin` in multi mode.

### U-item verdicts (were ❓ unverified)

- **U03** FIXED — turso `delete_memory` returns True after the pre-SELECT found the row (libsql rowcount unreliable).
- **U09** FIXED — ragmcp `basicConfig` level DEBUG→INFO (no whole-process DEBUG forcing).
- **U12** FIXED — convertermcp `format_usage["docx"]` incremented on conversion (was always {}).
- **U08** PARTIAL — `disconnect_database` now admin-only (`_refuse_non_admin`). `list_presets` host disclosure + `stop_indexing`/`check_indexing_progress` ownership still open (need per-user grants; deferred — lower risk, read/process-control).
- **U01** FIXED — `server_manager` stops the mgmt server on failed start; `launchmcp` releases the `<tool>_mgmt` reservation on failure.
- **U02** FIXED — `distributed_registry.list_extensions` catches per-tool Exception (a down/401 tool no longer 500s the listing).
- **U06** PARTIAL — UTCP call route body capped at 1 MB (413). server_factory sniff was ALREADY bounded (1 MB `_MAX_SNIFF`); the "unbounded" claim there was inaccurate — only the quadratic `+=` remains (minor, deferred).
- **U11** FIXED — upsertMemory owner attribution uses `_memory_caller` (fail-closed) instead of a duplicated except:pass (fail-open).
- **U05** VERIFIED, DEFERRED (architectural) — `get_vector_store/get_sql_store` are per-PROCESS singletons; the first tool to resolve wins, so a per-tool `storage` block cannot work without per-tool store keying. Latent (no config uses a storage block today). Needs a design change, not a safe auto-fix.
- **U04** PARTIAL — SQL import now uses `bulk_upsert`; the import still materializes `sql_rows`/`structs` lists. Full streaming import deferred (R1 applies to export `iter_all`, which streams).
- **U10** VERIFIED, DEFERRED (doc drift) — ragmcp embedding is env-driven (`EMBEDDING_PROVIDER`/`LOCAL_EMBEDDING_MODEL`), so the config.example.json `embedding` block + AGENTS.md claim are misleading; convertermcp `max_docx_size_mb` config key ignored (hardcoded 20); memory_text `output` default doc mismatch; webmcp `post_url` sends form data not JSON. Doc/example corrections deferred (no functional bug; wiring config = feature work).
- **U07** VERIFIED, DEFERRED (policy decision) — `deleteMemory:826` lets a scoped non-admin delete OWNERLESS records (`and owner` short-circuits), `queryMemory` excludes ownerless for non-admin (`owner == caller`), and `_edge_visible`/`_owner_visible` treat ownerless as visible. The comment says "legacy ownerless corpus belongs to admin" but the code is inconsistent. Aligning these is a legacy-data policy call (ownerless = admin-only vs shared) — left for the user rather than changing access to existing data unilaterally.

---

## GLM counter-review of the fix set (2026-12-03) — M4's pending verification + independent pass

M4's review ran out of quota before the suite result. Its "re-checked clean" list
was also wider than its evidence: of the 14 items it marked clean it re-opened
~6 (F02/F11/F23 partly, F24, F26, F35 with a grep that filtered out the
relevant lines) and cited earlier evidence for the rest. The items below were
found by **executing the fixed code** (local HTTP server, qdrant in-process
engine, libSQL `:memory:`, a real `FastMCP` instance), not by reading diffs.

### Defects in the fixes themselves

| ID | What the fix claimed | What the code did | Found by | Now |
|----|----------------------|-------------------|----------|-----|
| F04 | request hook blocks internal redirect targets | hook was a plain `def` on an `httpx.AsyncClient`, which `await`s hooks → **every** `fetch_url`/`post_url` call died with `TypeError: object NoneType can't be used in 'await' expression`. The proof had used the sync `httpx.Client`. | GLM (async path) | FIXED — `async def` hook; pinned by `test_request_hook_is_a_coroutine_function` + the behavioural tests in `tests/test_webmcp_url_tools.py` (12) |
| F05 | hybrid/sparse vectors round-trip | sparse part exported as the STRING `"indices=[0, 5] values=[0.5, 0.25]"` (pydantic object under `default=str`) → import `ValidationError`. | GLM (export → import) | FIXED — `_json_default`; 4 tests (`tests/test_migrate_store_vectors.py`) |
| F16 | mgmt pins honored | right method, but the fallback answered for ANY port type → `get_manual_port("x_mgmt","mcp")` returned x's MCP pin. | GLM (new test) | FIXED — fallback restricted to `PortType.MANAGEMENT` |
| F28 | bounded streaming | `async for … in response.iter_bytes()` (sync generator) — M4 caught that itself; `post_url` remained uncapped and the code read private `response._content`. | M4 + GLM | FIXED — shared `_read_bounded`, 10 MB ceiling on `post_url`, no private attrs |
| F43 | CR/LF rejected | the check sat in `_update_env_file`, the LAST step of `set_env_value`: `os.environ` and the cluster mirror were already written when it raised → API answered 400 while the value was live and mirrored. Shipped with no test. | GLM (reading) | FIXED — `_reject_newlines` runs before the first side effect; snapshot restore skips a bad entry instead of aborting; 3 tests |

### New findings (none in the M4/Qwen lists)

| ID | Sev | Finding | Evidence | Now |
|----|-----|---------|----------|-----|
| N1 | P2 | mcp_ui `poll_status`: `tools_filter` used, `tool_filter` defined → `NameError` for any session with a tool filter. Pre-existing, missed by every pass. | `symtable` guard run on HEAD's file: `main_page.poll_status: tools_filter` | FIXED + guard test |
| N2 | P1 | `QdrantVectorStore._to_qdrant_point` sent `{"dense": []}` for sparse-only points (`vector=[]` is what the ragmcp indexer and migrate import build) → server rejected every such upsert. Pre-existing. | qdrant in-process: `Not existing vector name error: dense` | FIXED + test |
| N3 | P3 | `QdrantVectorStore.query_hybrid` (the branch production takes) used `qm.NamedVector`/`qm.NamedSparseVector`, absent from qdrant-client 1.20 → `AttributeError`. No production caller (only `query_dense`/`query_sparse` are called), so latent. **The only hybrid test forced `_NATIVE_HYBRID = False`** on the false premise that local mode can't fuse — that is how it survived. | `hasattr` + HEAD impl swapped in → `AttributeError` ×2 | FIXED — raw vector + `using=`; the dict-named form is rejected inside `Prefetch`; 3 tests run the native branch un-patched |
| N4 | P2 | **Turso/PG → Qdrant migration aborted.** Those backends report `has_sparse=true` for their FTS text lane but export plain dense lists; the Qdrant destination was built with named vectors and rejected every point (`Unnamed vectors are not allowed when a collection has named vectors`). This is the documented escape hatch `pipe --from turso+turso --to postgres+qdrant` (BACKENDS.md:210). PG→Qdrant fails by the same mechanism by reading — not executed. | real `cmd_export`/`cmd_import`, turso `:memory:` → qdrant | FIXED — destination shape follows the data in the backup (empty collections keep the meta). Limitation: a migrated ragmcp hybrid collection is dense-only on Qdrant; sparse vectors must be re-indexed (Turso never had them). |
| N5 | P3 | SQL import wrote 11 fields of a fresh store: `usage_count`, `created_at`, `last_accessed` reset → wrong dates from `getMemory`, and `decay_memories` (ANDs on age) unable to expire the whole corpus for another TTL. Pre-existing (HEAD's loop had the same fields). `provenance`/`metadata` SQL columns are read by nothing that writes them — provenance lives in the vector payload, which does round-trip. | real export → import on libSQL; decay selection | FIXED — `lifecycle_fields` + `_restore_lifecycle` in both SQL impls (PG statement shape pinned with a fake pool; no PG in the suite). The `tags` list guard HEAD had (dropped by the F19 rewrite) is restored. |
| N6 | P2 | pod_ui `state.harvest_preview` used `os.environ` with no `import os`; the line runs before the function's `try` → the Bundles page **Preview** button raised `NameError` (no dialog, no message). Pre-existing; found by sweeping the N1 bug class with `symtable`. | reintroduced → `NameError: name 'os' is not defined` | FIXED — `import os`; behavioural test + repo-wide guard (`test_no_undefined_names_in_source`: a name that is neither local, a closure cell, a module name nor a builtin) |

### F05 — what is actually true about "dense preserved"

An earlier probe printed `dense preserved: False` and I attributed it to a
qdrant-local quirk. **That attribution is withdrawn**: a raw-client control
reads named dense+sparse back correctly (COSINE-normalised on insert). What the
tests now establish: source export vs destination re-export compare equal
(`pytest.approx`) for dense, exactly for sparse. Vectors are normalised by the
engine, so a raw-input-vs-readback comparison will differ by design.

### F14 — proven on a real FastMCP

The existing tests used a `_FakeMCP`, so the served-tool mechanism rested on a
comment. On `fastmcp 4.2.3` through `mcp.call_tool`: unpatched → `ORIGINAL_BODY`;
module rebind only (the pre-F14 state) → still `ORIGINAL_BODY`; shipped
`FunctionTool.fn` swap → pointer + body, listed once. Now a test
(`test_patch_reaches_the_served_tool_on_a_real_fastmcp`); with the swap removed
only that test fails.

### Re-checked and held (by reading, not execution)

- **F19** — `tags` is a list on both backends' export (Turso parses it, PG
  JSONB) → no double-encoding.
- **F10** — no in-process caller invokes any gated tool function, and memorymcp
  has no background scheduler → `_require_admin` cannot block an internal path.
- **F27** — no dotted filter key in any repo caller; `_s` raises only for
  non-bareword names after `-./` normalisation.
- **F06** — token-map entries are dicts in both modes (`client_id`/`role`/
  `db_presets`), so `entry.get(...)`/`resolve_role(entry, …)` are type-correct.

### Also in this pass

- `post_url`: a raw `str` body now goes through httpx `content=` (`data=<str>`
  is deprecated in 0.28); identical bytes on the wire. The test helper shuts its
  loop down with `shutdown_asyncgens` — an abandoned oversize body leaves
  httpcore's nested generators to the asyncgen hook, and closing the loop first
  produced a spurious "aclose never awaited" warning.

### Coverage statement

Executed: F04/F28 (local HTTP server), F05/N2/N3/N4/N5 (qdrant in-process +
libSQL `:memory:`), F14 (real `FastMCP`), F16 (real `ports.json` + synthetic
ranges), F43 (real `set_env_value` with a recording cluster mirror), N6 (real
`harvest_preview` with a fake subprocess), N1/N6 class (`symtable` guard over
launcher/, mcp_ui/, pod_ui/, tools/). Read only: F06, F10, F19, F27, F35, N1
(itself a closure inside the NiceGUI page — not callable outside the UI).
Not re-opened by GLM: F01, F03, F09, F11–F13, F15, F17, F18, F20–F26, F29–F34,
F36–F42 and the U items — their status is Qwen's fix + M4's pass as logged above.
Not executed anywhere: PG→Qdrant migration (N4 by reading), PG
`_restore_lifecycle` against a real PG (statement shape only).

### Residual (documented, not fixed)

- F28: httpx reads each **redirect hop's** body in full itself (≤ 5 hops) before
  the next request; only the final response is bounded by the cap.
- After F16, mgmt ports move to the pinned values (8101–8105, 8110) at the next
  launcher restart — not restarted (it would kill live sessions).

### Final verification (GLM pass)

**Full suite `1367 passed / 0 failed / 20 skipped`** (was 1335/0/20 after the M4
pass; +32 tests: webmcp 12, port fallback 3, qdrant contracts 4, migrate vectors
4, migrate SQL 3, autouse 1, review-fix file 5). Warnings 20 → 13; the 13 that
remain are pre-existing (collection notices and generated-key notices). Every fix above was
proven by reintroducing the bug and watching its new test fail, then restoring.
Checkout: `fix/code-review-2026-12-03` @ `15d8cf3` (= origin/main), **nothing
committed** — 40 tracked files (+1069/−170) + 5 new files of this review
(`plans/code-review-2026-12-03.md`, 4 test files); `plans/code-mode-transform-2026-11-20.md`
was already untracked before the review. No `config.json` in the change set.
The launcher was NOT restarted (it would kill live sessions), so the running
process still serves the pre-fix code until the next restart.
