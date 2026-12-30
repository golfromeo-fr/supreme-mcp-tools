#!/usr/bin/env python3
"""
Memory Tools - Core CRUD operations for memory management.

This module contains the main MCP tools for:
- upsertMemory: Store or update a memory
- queryMemory: Search memories with recency/usage weighting
- getMemory: Retrieve a specific memory by ID
- deleteMemory: Delete a memory
- listMemoryTypes: List available memory types
- decayOrExpire: Clean up expired memories
- attachProvenance: Add provenance metadata
- redactSensitive: Detect and redact PII
- getMemoryMetrics: Get system statistics
- onAgentAction: Capture agent action context
- getMemorySystemPrompt: Get LLM injection prompt
- reindexMemory: Re-index with new embedding model
- auditTrail: Get memory retrieval history
- mergeDuplicates: Find and merge duplicate memories

All tools use the FastMCP instance and utilities from memory_core.
"""

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from memory_core import (
    mcp, logger, vector_store, sql_store,
    COLLECTION_NAME, SCRIPT_DIR, MGMT_PORT, TOOL_NAME,
    generate_embedding, get_now_iso, get_memory_id,
    scroll_all, parse_memory_type,
    memory_item_to_payload, payload_to_memory_hit,
    MemoryItem, RetentionPolicy, ScoringWeights, score_relevance,
    redact_sensitive_text, check_sensitivity,
)
from shared.store_models import Filter, FieldCondition, MatchValue, MatchContains, PointStruct
from shared.relevance_scorer import (
    blend_hybrid, cosine_similarity, normalize_keyword_rows, type_boost,
)
from shared.tidy_state import (
    clear_state, current_fingerprint, load_state, max_drop,
    params_fingerprint, save_state, shrink_suspicious,
)
from text_utils import mergeable_owners, similarity_with_fallback, word_jaccard_similarity

# P3/P4 instrumentation (surfaced via getMemoryMetrics): keyword-lane usage,
# vector-only degradations, and tidy passes skipped by the state fingerprint.
_recall_stats = {
    "kw_lane_candidates": 0,
    "vector_only_fallback_count": 0,
    "tidy_skip_count": 0,
}

# Artifact store for large-text offloading. Import is side-effect-free:
# ArtifactStore.__init__ only reads env vars — the S3 client is created
# lazily on the first save/load/delete, so S3 is never initialized at import.
from shared.artifact_store import ArtifactStoreError, generate_artifact_key, get_artifact_store


# ============================================================================
# E3.5 — per-user memory scoping (identity from the request's auth key)
# ============================================================================

def _memory_caller() -> tuple[str | None, bool, bool]:
    """(client_id, is_admin, scoped) for the in-flight caller.

    scoped=False when identity is not applicable: mono mode (legacy single
    verifier without role entries), in-memory tests, or no auth header —
    the pre-E3 unrestricted behavior. role=admin sees/is allowed everything.

    With the user-store verifier installed (multi mode), an UNRESOLVABLE
    identity fails CLOSED (review 2026-10-18): the caller gets a distinct
    "unknown" owner namespace instead of the legacy/unscoped one, so an
    anonymous or broken request can never read or dedup-collide with
    admin-owned memories. Same discriminator as
    databasemcp.connections._current_caller_grants."""
    verifier = getattr(mcp, "auth", None)
    get_tokens = getattr(verifier, "tokens", None)
    user_store = bool(getattr(verifier, "is_user_store", False))
    if get_tokens is None:
        return ("unknown", False, True) if user_store else (None, False, False)
    try:
        from fastmcp.server.dependencies import get_http_request
        request = get_http_request()
        auth = (request.headers.get("authorization", "") or "")
        token = auth[7:] if auth.lower().startswith("bearer ") else \
            request.headers.get("x-api-key")
    except Exception:
        return ("unknown", False, True) if user_store else (None, False, False)
    if not token:
        return ("unknown", False, True) if user_store else (None, False, False)
    entry = get_tokens().get(token)
    if entry is None:
        return ("unknown", False, True) if user_store else (None, False, False)
    # Role via the ONE shared default (identity.resolve_role — the mono
    # map's role-less entry defaults to admin; user-store entries to user).
    from tools.shared.identity import resolve_role

    return entry.get("client_id"), resolve_role(entry, user_store) == "admin", True


def _owner_visible(payload: dict) -> bool:
    """F10 (review 2026-12-03): E3.5 owner scoping for single-memory reads/writes.
    Mirrors memory_graph._edge_visible (duplicated here to avoid a circular
    import): admins and mono see everything; a scoped non-admin sees only their
    own (legacy ownerless records belong to admin)."""
    caller, is_admin, scoped = _memory_caller()
    if not scoped or is_admin:
        return True
    owner = payload.get("owner")
    return owner is None or owner == "" or owner == caller


def _require_admin(action: str) -> str | None:
    """F10 (review 2026-12-03): cross-owner maintenance (decay/merge/reindex)
    affects EVERY user's memories, so it is admin-only in multi mode. Returns an
    error string for a scoped non-admin, else None (mono / admin proceed)."""
    _caller, is_admin, scoped = _memory_caller()
    if scoped and not is_admin:
        return f"Error: {action} is admin-only (it affects every user's memories)."
    return None


# For FEF V3 extensions
try:
    from launcher.tool_extensions import Extension, ExtensionType
    from tools.fef_integration import (
        ToolExtensionManager, register_common_extensions, setup_tool_extensions
    )
    FEF_V3_AVAILABLE = True
except ImportError:
    FEF_V3_AVAILABLE = False


# ============================================================================
# Artifact Store: large-text offloading
# ============================================================================

# Texts at or below this size stay inline in the point payload exactly as
# before; only larger texts move to the ArtifactStore (local filesystem under
# ~/.memorymcp/artifacts by default, S3/MinIO when S3_ENDPOINT et al. are set).
ARTIFACT_INLINE_THRESHOLD_BYTES = 8192


async def _store_large_text(memory_id: str, text: str, payload: dict) -> str | None:
    """
    Offload text above ARTIFACT_INLINE_THRESHOLD_BYTES to the ArtifactStore.

    On success the payload loses its "text" body and gains:
      - artifact_key:    storage key ("memories/<id>/memory.txt")
      - text_size_bytes: original UTF-8 size
    ("text_preview" with the first 200 chars is always present.)

    On save failure the text stays inline (pre-artifact behavior) — a sidecar
    outage must never lose memory content. Returns the artifact key or None.
    """
    size = len(text.encode("utf-8"))
    if size <= ARTIFACT_INLINE_THRESHOLD_BYTES:
        return None
    key = generate_artifact_key(memory_id, "memory", ".txt")
    try:
        await get_artifact_store().save(text, key, content_type="text/plain; charset=utf-8")
    except Exception as e:
        logger.warning(f"Artifact save failed for {key}, keeping text inline: {e}")
        return None
    payload.pop("text", None)
    payload["artifact_key"] = key
    payload["text_size_bytes"] = size
    return key


async def _rehydrate_payload_text(payload: dict) -> tuple[str, str | None]:
    """
    Return (text, warning) for a memory payload, handling both shapes.

    Payload has "text"         -> legacy/inline shape, returned unchanged.
    Payload has "artifact_key" -> full text fetched from the ArtifactStore;
                                  on any fetch failure the stored
                                  "text_preview" is returned with a warning
                                  instead of raising (a read must not fail
                                  because the sidecar blob did).
    """
    if "text" in payload:
        return payload.get("text") or "", None
    key = payload.get("artifact_key")
    if not key:
        return payload.get("text_preview", ""), None
    try:
        data = await get_artifact_store().load(key)
    except (ArtifactStoreError, OSError, ValueError) as e:
        warning = f"artifact fetch failed for {key}: {e}"
        logger.warning(f"Rehydrate: {warning}")
        return payload.get("text_preview", ""), warning
    if data is None:
        warning = f"artifact missing from store: {key}"
        logger.warning(f"Rehydrate: {warning}")
        return payload.get("text_preview", ""), warning
    return data.decode("utf-8", errors="replace"), None


async def _delete_artifact_key(key: str | None) -> None:
    """Best-effort delete of an artifact sidecar (no orphaned blobs)."""
    if not key:
        return
    try:
        await get_artifact_store().delete(key)
    except Exception as e:
        logger.warning(f"Artifact delete failed for {key}: {e}")


# ============================================================================
# MCP Tools: CRUD Operations
# ============================================================================

@mcp.tool()
async def upsertMemory(
    text: str,
    memory_type: str = "concept",
    source: str = "agent_action",
    tags: list[str] | None = None,
    path: str | None = None,
    commit: str | None = None,
    agent_id: str | None = None,
    retention_policy: str = "auto-delete",
    embedding: list[float] | None = None,
    memory_id: str | None = None,
) -> str:
    """
    Store or update a memory.

    💡 Tip: After discovering useful patterns, solving tricky bugs, or learning something
    novel about the codebase, use this to remember it. Future-you will thank you!

    Args:
        text: The memory content to store (required)
        memory_type: Type of memory - code_pattern, architectural_decision, trick, plan, lesson, concept, idea, decision
        source: Where this memory came from - URL, file path, or "agent_action"
        tags: List of tags for filtering, e.g., ["plan", "trick", "pattern"]
        path: File path if applicable
        commit: Git commit hash if applicable
        agent_id: Agent identifier if applicable
        retention_policy: "permanent", "temp", or "auto-delete" (default: auto-delete)
        embedding: Pre-computed embedding vector (optional, will auto-generate if not provided)
        memory_id: Existing memory ID to update (optional, creates new if omitted)

    Returns:
        Memory ID of stored or updated memory
    """
    logger.info(f"upsertMemory: {'update' if memory_id else 'create'}, type={memory_type}, text_len={len(text)}")

    if not vector_store:
        return "Error: Qdrant client not initialized"

    # Check sensitivity and redact if needed
    sensitivity = check_sensitivity(text)
    if sensitivity != "low":
        # redact_sensitive_text returns a plain str unless return_matches=True
        # (a former tuple-only signature made this unpack crash on every
        # medium/high-sensitivity upsert — caught by the C3 e2e test)
        text = redact_sensitive_text(text)
        logger.info(f"Redacted PII from memory, sensitivity={sensitivity}")

    # Generate embedding if not provided
    if embedding is None:
        import asyncio
        embedding = await asyncio.to_thread(generate_embedding, text)
        if embedding is None:
            return "Error: Could not generate embedding. Install sentence-transformers or provide embedding."

    # Use existing ID or generate a new one
    is_update = memory_id is not None
    if not is_update:
        memory_id = get_memory_id()
    now = get_now_iso()

    item = MemoryItem(
        id=memory_id,
        text=text,
        type=parse_memory_type(memory_type),
        source=source,
        tags=tags or [],
        path=path,
        commit=commit,
        agent_id=agent_id,
        timestamp=now,
        retention_policy=RetentionPolicy(retention_policy) if retention_policy else RetentionPolicy.AUTO_DELETE,
    )

    payload = memory_item_to_payload(item)
    payload["sensitivity"] = sensitivity
    # E3.5/E3.6 owner attribution: the memory belongs to the caller, and the
    # caller id keys the SQL dedup hash namespace (owner-mixed text_hash).
    # Admin may pass an explicit owner to create shared memories — not yet a
    # tool parameter (verified 2026-10-07); if added, the hash must switch to
    # the effective owner. Legacy records (no owner) are treated as
    # admin-owned. This block was previously duplicated back-to-back.
    # U11 (review 2026-12-03): use the ONE shared resolver (_memory_caller)
    # instead of a duplicated try/except:pass block. The old block failed OPEN
    # (no owner) when identity resolution raised in multi mode, writing an
    # unowned, admin-visible memory the author could not read back. _memory_caller
    # fails CLOSED ("unknown" namespace) under the user-store verifier and stays
    # unscoped in mono — consistent with query/delete scoping.
    _owner_client_id, _owner_is_admin, _owner_scoped = _memory_caller()
    if _owner_scoped and _owner_client_id:
        payload["owner"] = _owner_client_id
    # M1 (review 2026-10-24): with a SQL store, run its dedup FIRST and use
    # the resolved id everywhere (artifact key + vector point). The old order
    # — vector write, then SQL dedup, then remap — left a fresh duplicate
    # vector point under the new uuid on every hash-equal re-store.
    actual_id = memory_id
    if sql_store.is_available:
        try:
            actual_id = sql_store.upsert_memory(
                memory_id=memory_id,
                text=text,
                memory_type=memory_type,
                source=source,
                tags=tags or [],
                path=path,
                commit=commit,
                agent_id=agent_id,
                sensitivity=sensitivity,
                retention_policy=retention_policy,
                owner=_owner_client_id,
            )
        except Exception as e:
            # A SQL failure must not lose the memory — continue vector-only
            # (the same posture as the no-SQL mode).
            logger.error(f"SqlStore upsert failed (continuing vector-only): {e}")
            actual_id = memory_id
    if actual_id != memory_id:
        logger.info(f"SqlStore dedup: remapping {memory_id} -> {actual_id}")
        memory_id = actual_id
        # The dedup target's vector point already exists — refresh it below
        # and clean up its artifact sidecar if the text replaces it.
        is_update = True

    # When updating, read the existing payload so (a) a replaced artifact
    # sidecar can be cleaned up (no orphaned blobs) and (b) the merge below
    # can preserve accumulated state.
    old_artifact_key = None
    old_payload: dict | None = None
    if is_update:
        try:
            existing = vector_store.retrieve(COLLECTION_NAME, [memory_id], with_payload=True)
            if existing:
                old_payload = dict(existing[0].payload or {})
                old_artifact_key = old_payload.get("artifact_key")
        except Exception as e:
            logger.warning(f"Could not read existing payload of {memory_id}: {e}")

    # Large texts move to the ArtifactStore; the payload keeps a light
    # reference (artifact_key + text_preview + text_size_bytes).
    artifact_key = await _store_large_text(memory_id, text, payload)
    if old_artifact_key and old_artifact_key != artifact_key:
        await _delete_artifact_key(old_artifact_key)

    # Branch-review fix (M1 regression): an update / dedup remap must not
    # RESET accumulated state — the fresh payload carries usage_count=0, an
    # empty provenance, and no edges, and the old wholesale upsert wiped the
    # surviving point's usage stats and graph links on every identical
    # re-store. Merge instead: fresh fields win, accumulated state survives.
    # Artifact bookkeeping (artifact_key / text_size_bytes) is NEVER carried
    # over — a big→small update deletes the old blob, and a stale key would
    # point at it (caught by test_update_to_small_text_deletes_old_artifact).
    if is_update and old_payload:
        preserved = ("usage_count", "edges", "provenance", "created_at", "owner")
        merged = dict(old_payload)
        for k in ("artifact_key", "text_size_bytes"):
            merged.pop(k, None)
        # F03 (review 2026-12-03): small→big update offloads text to the
        # ArtifactStore (_store_large_text pops "text" from the fresh payload).
        # The merge starts from old_payload, which still carries the OLD inline
        # "text"; without this pop the stale text survives next to the new
        # artifact_key and _rehydrate_payload_text short-circuits on it, serving
        # the previous content forever. Drop it whenever the fresh payload
        # offloaded (artifact_key set).
        if artifact_key:
            merged.pop("text", None)
        for k, v in payload.items():
            if k not in preserved:
                merged[k] = v
        payload = merged

    # Upsert to Qdrant (single point under the RESOLVED id — no duplicates)
    try:
        vector_store.upsert(
            COLLECTION_NAME,
            [PointStruct(id=memory_id, vector=embedding, payload=payload)]
        )
        logger.info(f"{'Updated' if is_update else 'Stored'} memory {memory_id}")
        return memory_id

    except Exception as e:
        logger.error(f"Failed to store memory: {e}")
        return f"Error: {str(e)}"


async def _keyword_lane_scores(query: str, k: int,
                               memory_type: str | None,
                               agent_id: str | None) -> dict[str, float]:
    """
    P3 keyword lane: SqlStore.search_text (PG pg_trgm / Turso FTS5)
    normalized to [0,1]. Returns {} when no SQL backend is configured or the
    lane fails — the caller degrades to a vector-only query and counts it in
    _recall_stats. Rows arrive best-first from both impls (OQ5).
    """
    if not sql_store.is_available:
        _recall_stats["vector_only_fallback_count"] += 1
        return {}
    try:
        rows = sql_store.search_text(query, limit=max(k * 3, k),
                                     memory_type=memory_type, agent_id=agent_id)
        return normalize_keyword_rows(rows)
    except Exception as e:
        logger.warning(f"Keyword lane failed ({e}); vector-only query")
        _recall_stats["vector_only_fallback_count"] += 1
        return {}


@mcp.tool()
async def queryMemory(
    query: str,
    k: int = 10,
    memory_type: str | None = None,
    tags: list[str] | None = None,
    agent_id: str | None = None,
    recency_weight: float = 0.5,
    kw_weight: float | None = None,
) -> str:
    """
    Query memories with recency and usage weighting (plus a keyword lane).

    💡 Tip: Before starting a new task, query memory for relevant past learnings.
    When stuck, search for similar problems others have solved.

    Args:
        query: Search query text
        k: Number of results to return (default: 10)
        memory_type: Filter by memory type (optional)
        tags: Filter by tags (optional)
        agent_id: Filter by agent ID (optional)
        recency_weight: Weight for recency vs semantic similarity (0-1, higher = more recency)
        kw_weight: Keyword-lane weight for hybrid recall (0-1). None →
            MEMORY_KW_WEIGHT (default 0.35). 0 disables the lane and
            reproduces the pre-P3 vector-only query. Final score =
            (1-kw_weight)·(semantic/recency blend) + kw_weight·(keyword score
            + type boost). With a SQL backend the lane is pg_trgm/FTS5;
            without one, a cheap Jaccard keyword signal over the vector hits
            is used instead.

    Returns:
        Formatted list of memory hits with scores
    """
    logger.info(f"queryMemory: query={query[:50]}..., k={k}")

    if not vector_store:
        return "Error: Qdrant client not initialized"

    import asyncio
    query_embedding = await asyncio.to_thread(generate_embedding, query)
    if query_embedding is None:
        return "Error: Could not generate query embedding"

    # Build filter
    conditions = []
    if memory_type:
        conditions.append(FieldCondition(key="memory_type", match=MatchValue(value=memory_type)))
    if agent_id:
        conditions.append(FieldCondition(key="agent_id", match=MatchValue(value=agent_id)))
    if tags:
        for tag in tags:
            conditions.append(FieldCondition(key="tags", match=MatchContains(value=tag)))

    # E3.5 owner scoping: non-admin callers see only their own memories
    # (legacy corpus without an owner belongs to admin)
    _caller, _is_admin, _scoped = _memory_caller()
    if _scoped and not _is_admin:
        conditions.append(FieldCondition(key="owner", match=MatchValue(value=_caller)))

    search_filter = Filter(must=conditions) if conditions else None

    # P3 keyword-lane weight: call-time param wins; MEMORY_KW_WEIGHT sets the
    # default (0.35). 0 disables the lane and reproduces the pre-P3 query.
    if kw_weight is None:
        try:
            kw_weight = float(os.getenv("MEMORY_KW_WEIGHT", "0.35"))
        except ValueError:
            kw_weight = 0.35
    kw_weight = min(1.0, max(0.0, kw_weight))

    # Perform search
    try:
        results = vector_store.query_dense(
            COLLECTION_NAME,
            query_embedding,
            limit=k,
            filter=search_filter,
        )

        weights = ScoringWeights()
        weights.alpha = 1.0 - recency_weight
        weights.beta = recency_weight
        weights.gamma = 0.0

        now_iso = get_now_iso()
        usage_updates: dict[int, list[str]] = {}

        # --- vector lane candidates --------------------------------------
        candidates: dict[str, dict] = {}
        for result in results:
            payload = result.payload
            payload["id"] = str(result.id)

            # Artifact-backed payloads: fetch the full text before scoring
            # and rendering (degrades to text_preview on fetch failure).
            text, _warning = await _rehydrate_payload_text(payload)
            payload["text"] = text

            candidates[str(result.id)] = {"payload": payload, "semantic_score": result.score}

        # --- keyword lane (P3 hybrid recall) ------------------------------
        kw_scores: dict[str, float] = {}
        if kw_weight > 0:
            kw_scores = await _keyword_lane_scores(query, k, memory_type, agent_id)
            if not kw_scores:
                # No SQL lane: cheap Jaccard keyword signal over the vector
                # candidates (zero new dependencies).
                for cid, cand in candidates.items():
                    j = word_jaccard_similarity(query, cand["payload"].get("text", ""))
                    if j:
                        kw_scores[cid] = j
            if kw_scores:
                _recall_stats["kw_lane_candidates"] += len(kw_scores)

            # kw-only candidates: fetch payload + stored vector so the blend
            # uses a true semantic score (one retrieve for ≤3k ids).
            kw_only_ids = [pid for pid in kw_scores if pid not in candidates]
            if kw_only_ids:
                for point in vector_store.retrieve(COLLECTION_NAME, kw_only_ids,
                                                   with_payload=True, with_vectors=True):
                    payload = point.payload or {}
                    payload["id"] = str(point.id)
                    text, _warning = await _rehydrate_payload_text(payload)
                    payload["text"] = text
                    sem = cosine_similarity(query_embedding, point.vector) if point.vector else 0.0
                    candidates[str(point.id)] = {"payload": payload, "semantic_score": sem}

            # Owner post-filter: SQL rows carry no owner column (P1 kept the
            # dedup hash owner-mixed instead), so drop kw-only hits the
            # caller must not see. Vector-lane hits were already scoped by
            # the Qdrant owner filter.
            if _scoped and not _is_admin:
                for pid in [p for p in kw_scores if p in candidates]:
                    if (candidates[pid]["payload"] or {}).get("owner") != _caller:
                        candidates.pop(pid, None)
                        kw_scores.pop(pid, None)

        # --- blend, rank, trim ---------------------------------------------
        hits = []
        for cid, cand in candidates.items():
            payload = cand["payload"]
            current_blend = score_relevance(
                payload, query_embedding, weights,
                semantic_score=cand["semantic_score"] if cand["semantic_score"] is not None else 0.0,
            )
            if kw_weight > 0:
                boost = type_boost(payload.get("memory_type"), query)
                final = blend_hybrid(current_blend, kw_scores.get(cid, 0.0) + boost, kw_weight)
            else:
                final = current_blend

            hit = payload_to_memory_hit(payload, cand["semantic_score"] or 0.0)
            hit.score = final
            hits.append(hit)

        hits.sort(key=lambda h: h.score, reverse=True)
        hits = hits[:k]

        for hit in hits:
            payload = candidates[hit.id]["payload"]
            new_usage = payload.get("usage_count", 0) + 1
            usage_updates.setdefault(new_usage, []).append(hit.id)

        for new_usage, point_ids in usage_updates.items():
            vector_store.set_payload(
                COLLECTION_NAME,
                {"last_accessed": now_iso, "usage_count": new_usage},
                ids=point_ids,
            )

        # Format output
        if not hits:
            return "No memories found matching query."

        output = f"Found {len(hits)} memories:\n\n"
        for i, hit in enumerate(hits, 1):
            output += f"{i}. [{hit.type.value}] (score: {hit.score:.3f})\n"
            output += f"   {hit.text[:150]}{'...' if len(hit.text) > 150 else ''}\n"
            if hit.tags:
                output += f"   Tags: {', '.join(hit.tags)}\n"
            output += f"   Accessed {hit.usage_count}x, last at {hit.last_accessed}\n\n"

        return output

    except Exception as e:
        logger.error(f"Query failed: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def getMemory(memory_id: str) -> str:
    """
    Get a specific memory by ID.

    💡 Tip: Use when you have a memory ID from a previous query and want the full content.

    Args:
        memory_id: UUID of the memory

    Returns:
        Full memory details
    """
    if not vector_store:
        return "Error: Qdrant client not initialized"

    try:
        pg_mem = sql_store.get_memory(memory_id) if sql_store.is_available else None

        results = vector_store.retrieve(
            COLLECTION_NAME,
            [memory_id],
            with_payload=True,
        )

        if not results:
            return f"Memory not found: {memory_id}"

        payload = results[0].payload
        # F10: owner scoping — a scoped non-admin may only read their own memory
        # (was unscoped: any caller could read any memory by id in multi mode).
        if not _owner_visible(payload):
            return f"Memory not found: {memory_id}"
        payload["id"] = str(results[0].id)

        # Artifact-backed payloads: fetch the full text (falls back to the
        # stored preview with a warning if the artifact store fails).
        text, artifact_warning = await _rehydrate_payload_text(payload)
        payload["text"] = text

        # Update usage
        new_usage = (payload.get("usage_count", 0)) + 1
        now_iso = get_now_iso()
        vector_store.set_payload(
            COLLECTION_NAME,
            {
                "last_accessed": now_iso,
                "usage_count": new_usage,
            },
            ids=[memory_id],
        )

        payload["usage_count"] = new_usage
        payload["last_accessed"] = now_iso
        hit = payload_to_memory_hit(payload, 1.0)
        output = f"""Memory Details:
ID: {hit.id}
Type: {hit.type.value}
Source: {hit.source}
Tags: {', '.join(hit.tags) if hit.tags else 'none'}
Created: {hit.created_at}
Last Accessed: {hit.last_accessed}
Usage Count: {hit.usage_count}
Retention: {payload.get('retention_policy', 'unknown')}

Content:
{hit.text}
"""

        if payload.get('provenance'):
            output += f"\nProvenance: {json.dumps(payload['provenance'], indent=2)}"

        if artifact_warning:
            output += f"\nWarning: {artifact_warning} — showing stored preview."

        # Show edges (graph links)
        edges = payload.get("edges", [])
        forward = [e for e in edges if not e.get("relation", "").startswith("back:")]
        if forward:
            output += "\n\nLinks:"
            for e in forward:
                to_id = e.get("to", "")[:8]
                rel = e.get("relation", "related_to")
                lbl = e.get("label", "")
                output += f"\n  → {to_id}... [{rel}]"
                if lbl:
                    output += f" — {lbl}"

        return output

    except Exception as e:
        logger.error(f"Get memory failed: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def listMemories(
    limit: int = 20,
    offset: int = 0,
    tag: str | None = None,
    sort: str = "recent",
) -> dict:
    """
    Browse memories page by page (management/Explorer tool).

    Unlike queryMemory (semantic search with scoring), this is a paged scan
    for browsing: no embedding, no scoring, no usage-count side effects.

    Args:
        limit: Page size (1-100, default 20)
        offset: Number of records to skip (0-based)
        tag: Optional tag filter (substring match)
        sort: "recent" (newest insertions first, default) or "oldest"

    Returns:
        {"memories": [{id, preview, memory_type, tags, sensitivity,
                       created_at, last_accessed, usage_count, source}],
         "total", "offset", "limit", "next_offset"}
        total is exact for unfiltered scans; with a tag filter it is the
        prefix length scanned so far (page until next_offset is None).
    """
    logger.info(f"listMemories: limit={limit}, offset={offset}, tag={tag}, sort={sort}")
    if not vector_store:
        return {"error": "vector store not initialized"}

    import asyncio
    client_id, _is_admin, _scoped = _memory_caller()
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    conditions = []
    if tag:
        conditions.append(FieldCondition(key="tags", match=MatchContains(value=tag)))
    if _scoped and not _is_admin:
        conditions.append(FieldCondition(key="owner", match=MatchValue(value=client_id)))
    filt = Filter(must=conditions) if conditions else None

    try:
        # Management browse: bounded full filtered scan (stores are small —
        # hundreds of records; the cap keeps a pathological store bounded).
        # scroll's rowid cursor is the ABC's only position-aware primitive.
        SCAN_BATCH = 250
        SCAN_CAP = 2500
        points: list = []
        cursor = None
        while len(points) < SCAN_CAP:
            batch, next_cursor = await asyncio.to_thread(
                vector_store.scroll,
                COLLECTION_NAME,
                limit=min(SCAN_BATCH, SCAN_CAP - len(points)),
                offset=cursor,
                with_payload=True,
                filter=filt,
            )
            points.extend(batch)
            if not batch or next_cursor is None:
                break
            cursor = next_cursor
    except Exception as e:
        logger.error(f"listMemories scroll failed: {e}")
        return {"error": str(e)}

    total = len(points)
    if sort != "oldest":
        points.reverse()  # insertion (rowid) order -> newest first
    page = points[offset:offset + limit]

    memories = []
    for p in page:
        payload = dict(p.payload or {})
        text = payload.get("text") or payload.get("text_preview") or ""
        memories.append({
            "id": str(p.id),
            "preview": text[:200],
            "memory_type": payload.get("memory_type", ""),
            "tags": payload.get("tags", []) if isinstance(payload.get("tags"), list) else [],
            "sensitivity": payload.get("sensitivity", ""),
            "created_at": payload.get("created_at", ""),
            "last_accessed": payload.get("last_accessed", ""),
            "usage_count": payload.get("usage_count", 0),
            "source": payload.get("source", ""),
        })

    return {
        "memories": memories,
        "total": total,
        "offset": offset,
        "limit": limit,
        "next_offset": (offset + limit) if offset + limit < len(points) else None,
    }


@mcp.tool()
async def deleteMemory(memory_id: str) -> str:
    """
    Delete a memory by ID.

    💡 Tip: Use to remove outdated or incorrect memories.

    Args:
        memory_id: UUID of the memory to delete

    Returns:
        Success or error message
    """
    if not vector_store:
        return "Error: Qdrant client not initialized"
    _caller, _is_admin, _scoped = _memory_caller()
    try:
        existing = vector_store.retrieve(COLLECTION_NAME, [memory_id], with_payload=True)
        if existing:
            owner = (existing[0].payload or {}).get("owner")
            if _scoped and not _is_admin and owner and owner != _caller:
                return "Memory not found"
    except Exception as e:
        logger.warning(f"Could not read payload of {memory_id}: {e}")

    try:
        # Read the payload first so the artifact sidecar can be removed too.
        artifact_key = None
        try:
            existing = vector_store.retrieve(COLLECTION_NAME, [memory_id], with_payload=True)
            if existing:
                artifact_key = existing[0].payload.get("artifact_key")
        except Exception as e:
            logger.warning(f"Could not read payload of {memory_id} before delete: {e}")

        # ORDER MATTERS: SQL metadata first, vector point last. A failure
        # in between then leaves a VISIBLE memory (vector point intact,
        # metadata row gone) that a retry can finish — the reverse order
        # orphaned invisible SQL rows (22 found in the live store,
        # 2026-09-13) that nothing would ever retry.
        if sql_store.is_available:
            sql_store.delete_memory(memory_id)
        else:
            logger.warning(
                f"SQL store unavailable — deleting {memory_id} without "
                "metadata cleanup (row may linger)")
        vector_store.delete(
            COLLECTION_NAME,
            ids=[memory_id],
        )
        await _delete_artifact_key(artifact_key)
        # P4 row-count invariant: a single delete invalidates the tidy
        # fingerprint so the next maintenance pass recomputes honestly.
        clear_state()
        logger.info(f"Deleted memory {memory_id}")
        return f"Deleted memory: {memory_id}"

    except Exception as e:
        logger.error(f"Delete failed: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def listMemoryTypes() -> str:
    """
    List available memory types.

    💡 Tip: Use to see what types of memories you can store. Each type serves
    a different purpose - patterns for code idioms, tricks for clever solutions,
    plans for project direction, lessons for things to avoid.

    Returns:
        List of memory types with descriptions
    """
    types_info = {
        "code_pattern": "Useful coding idiom or pattern discovered in the codebase",
        "architectural_decision": "Why a particular approach or design was chosen",
        "trick": "Clever workaround or unexpected solution to a problem",
        "plan": "Project direction, roadmap, or planned changes",
        "lesson": "Something that went wrong and should be avoided in the future",
        "concept": "General understanding or knowledge gained",
        "idea": "Novel concept or suggestion",
        "decision": "Significant choice made with its context and reasoning",
    }

    output = "Available Memory Types:\n\n"
    for type_name, description in types_info.items():
        output += f"• {type_name}: {description}\n"

    return output


@mcp.tool()
async def decayOrExpire(
    ttl_days: int = 30,
    min_usage_count: int = 0,
    dry_run: bool = True,
    force: bool = False,
) -> str:
    """
    Clean up expired memories based on TTL and usage.

    💡 Tip: Call periodically to clean up temporary memories and enforce
    retention policies. Use dry_run=true first to see what would be deleted.

    P4 guards: a fingerprint skip short-circuits unchanged stores (same
    parameters only), a shrunken store read requires force=true (suspected
    degraded scroll), and a destructive pass deleting more than
    max(MEMORY_TIDY_MAX_DROP_ABS, MEMORY_TIDY_MAX_DROP_FRAC·N) is refused.

    Args:
        ttl_days: Delete memories not accessed in this many days (default: 30)
        min_usage_count: Delete memories with fewer accesses than this
        dry_run: If True, only report what would be deleted (default: True)
        force: Run even when the fingerprint/shrink guards would skip or block

    Returns:
        Summary of cleanup operation
    """
    if not vector_store:
        return "Error: Qdrant client not initialized"
    gate = _require_admin("decayOrExpire")
    if gate:
        return gate

    try:
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=ttl_days)

        # Get all points
        all_points = await asyncio.to_thread(scroll_all, COLLECTION_NAME)

        # --- P4 guards ----------------------------------------------------
        params_fp = params_fingerprint(ttl_days=ttl_days, min_usage_count=min_usage_count)
        pre_fp = current_fingerprint(all_points)
        state = load_state()
        if not force and state.get("fp") == pre_fp and state.get("params_fp") == params_fp:
            _recall_stats["tidy_skip_count"] += 1
            return ("Nothing changed since the last decay pass (fingerprint match) — "
                    "nothing to do. Use force=true to run anyway.")
        suspicious = shrink_suspicious(int(state.get("count") or 0), len(all_points))
        if not force and suspicious:
            return (f"Refusing to run: store holds {len(all_points)} memories but the last "
                    f"pass recorded {state.get('count')} — a shrunken read is suspected "
                    f"(degraded scroll or a wipe outside this tool). Verify and retry with "
                    f"force=true. (Tunable via MEMORY_TIDY_MAX_DROP_ABS / _FRAC.)")

        to_delete = []
        for point in all_points:
            payload = point.payload
            last_accessed = payload.get("last_accessed")
            usage_count = payload.get("usage_count", 0)
            retention = payload.get("retention_policy", "auto-delete")

            # Skip permanent memories
            if retention == "permanent":
                continue

            should_delete = False

            # Check TTL - expired if last accessed (or created) before cutoff
            ts = last_accessed or payload.get("created_at")
            ttl_expired = False
            if ts:
                last_time = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                if last_time < cutoff:
                    ttl_expired = True

            # Check usage - too low if under threshold
            low_usage = usage_count < min_usage_count

            # Delete if BOTH conditions hold: TTL expired AND low usage,
            # OR if TTL expired with no usage threshold,
            # OR if explicitly low usage and not freshly created
            if ttl_expired and low_usage:
                should_delete = True
            elif ttl_expired and min_usage_count == 0:
                should_delete = True
            elif low_usage:
                created_at = payload.get("created_at")
                if created_at:
                    created_time = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                    age_days = (datetime.now(timezone.utc) - created_time).days
                    if age_days > ttl_days:
                        should_delete = True

            if should_delete:
                to_delete.append(str(point.id))

        if dry_run:
            note = (f"\n⚠ Store shrank vs the last pass ({state.get('count')} → {len(all_points)}) — "
                    f"this view may be degraded; the destructive pass will require force=true."
                    ) if suspicious else ""
            return f"Would delete {len(to_delete)} memories (ttl={ttl_days}d, min_usage={min_usage_count})\nIDs: {to_delete[:10]}{'...' if len(to_delete) > 10 else ''}{note}"
        else:
            allowed = max_drop(len(all_points))
            if len(to_delete) > allowed:
                return (f"Refusing to delete {len(to_delete)} of {len(all_points)} memories — "
                        f"that exceeds the over-deletion floor ({allowed}). Tighten "
                        f"ttl_days/min_usage_count, or raise MEMORY_TIDY_MAX_DROP_ABS/_FRAC "
                        f"if this is expected. Nothing was deleted.")
            if to_delete:
                # Remove artifact sidecars of the doomed memories first
                # (no orphaned blobs).
                keys_by_id = {str(p.id): p.payload.get("artifact_key") for p in all_points}
                for memory_id in to_delete:
                    await _delete_artifact_key(keys_by_id.get(memory_id))
                vector_store.delete(
                    COLLECTION_NAME,
                    ids=to_delete,
                )
            # F11 (review 2026-12-03): delete SQL rows by the SAME id list the
            # vector lane chose. The old sql_store.decay_memories() used a
            # divergent predicate — `usage_count < min_usage_count` is never true
            # at the default 0 — so it deleted 0 SQL rows while N vector points
            # went, orphaning metadata. Deleting by id guarantees parity.
            pg_deleted = 0
            if sql_store.is_available:
                for mid in to_delete:
                    try:
                        if sql_store.delete_memory(mid):
                            pg_deleted += 1
                    except Exception as de:
                        logger.warning(f"SQL decay delete failed for {mid}: {de}")
            survivors = [p for p in all_points if str(p.id) not in set(to_delete)]
            save_state(current_fingerprint(survivors), len(survivors), params_fp)
            return f"Deleted {len(to_delete)} expired from Qdrant, {pg_deleted} from SQL backend"

    except Exception as e:
        logger.error(f"Decay/expire failed: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def attachProvenance(
    memory_id: str,
    source: str,
    model_version: str | None = None,
    confidence: float | None = None,
    notes: str | None = None,
) -> str:
    """
    Add provenance metadata to a memory.

    💡 Tip: When storing agent-generated content, attach provenance so future
    queries can trace the source and confidence of the memory.

    Args:
        memory_id: UUID of the memory
        source: Source of the memory (e.g., "git diff", "user input", "llm_generated")
        model_version: Version of embedding model used
        confidence: Confidence score (0-1)
        notes: Additional notes

    Returns:
        Success or error message
    """
    if not vector_store:
        return "Error: Qdrant client not initialized"

    try:
        provenance = {
            "source": source,
            "model_version": model_version,
            "confidence": confidence,
            "timestamp": get_now_iso(),
            "notes": notes,
        }

        # Get current payload
        results = vector_store.retrieve(
            COLLECTION_NAME,
            [memory_id],
            with_payload=True,
        )

        if not results:
            return f"Memory not found: {memory_id}"

        # F10: owner scoping before mutating another user's memory provenance.
        if not _owner_visible(results[0].payload):
            return f"Memory not found: {memory_id}"

        current_provenance = results[0].payload.get("provenance", {})
        if isinstance(current_provenance, dict):
            # Append to existing provenance list
            if "history" not in current_provenance:
                current_provenance["history"] = []
            current_provenance["history"].append(provenance)
        else:
            current_provenance = {"history": [provenance]}

        vector_store.set_payload(
            COLLECTION_NAME,
            {"provenance": current_provenance},
            ids=[memory_id],
        )

        return f"Added provenance to memory {memory_id}"

    except Exception as e:
        logger.error(f"Attach provenance failed: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def redactSensitive(
    text: str,
    mask_char: str = "█",
) -> str:
    """
    Detect and redact PII from text.

    💡 Tip: Before storing memories that might contain secrets, keys, or personal
    info, use this to check and redact sensitive content.

    Args:
        text: Text to check and redact
        mask_char: Character for masking (default: █)

    Returns:
        Redacted text with sensitivity level
    """
    from memory_core import get_redactor
    
    redactor = get_redactor()
    redacted, matches = redactor.redact(text, mask_char)
    sensitivity = redactor.get_sensitivity_level(text)

    output = f"Sensitivity: {sensitivity}\n"
    output += f"PII matches found: {len(matches)}\n\n"
    output += f"Redacted text:\n{redacted}"

    return output


@mcp.tool()
async def getMemoryMetrics() -> str:
    """
    Get memory system metrics and statistics.

    💡 Tip: Check this to monitor memory system health, storage usage,
    and retrieval patterns.

    Returns:
        Formatted metrics report
    """
    if not vector_store:
        return "Error: Qdrant client not initialized"

    try:
        # Get collection info
        info = vector_store.get_collection(COLLECTION_NAME)
        total = info.points_count

        # Scroll for payload stats
        all_points = await asyncio.to_thread(scroll_all, COLLECTION_NAME)

        by_type = {}
        by_agent = {}
        total_usage = 0

        for point in all_points:
            payload = point.payload
            mtype = payload.get("memory_type", "unknown")
            agent = payload.get("agent_id", "unknown")
            usage = payload.get("usage_count", 0)

            by_type[mtype] = by_type.get(mtype, 0) + 1
            by_agent[agent] = by_agent.get(agent, 0) + 1
            total_usage += usage

        sql_stats = sql_store.get_metrics() if sql_store.is_available else {}

        output = f"""Memory System Metrics
====================

Total Memories: {total}

By Type:
"""
        for mtype, count in sorted(by_type.items()):
            output += f"  {mtype}: {count}\n"

        output += f"\nBy Agent:\n"
        for agent, count in sorted(by_agent.items(), key=lambda x: -x[1])[:5]:
            output += f"  {agent}: {count}\n"

        output += f"\nTotal Retrieval Count: {total_usage}\n"
        output += f"Avg Usage per Memory: {total_usage / total if total > 0 else 0:.2f}\n"

        output += (
            f"\nRecall instrumentation (process lifetime):\n"
            f"  kw-lane candidates fused: {_recall_stats['kw_lane_candidates']}\n"
            f"  vector-only fallbacks (no SQL / lane failure): {_recall_stats['vector_only_fallback_count']}\n"
            f"  tidy passes skipped (unchanged fingerprint): {_recall_stats['tidy_skip_count']}\n"
        )

        return output

    except Exception as e:
        logger.error(f"Metrics failed: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def onAgentAction(
    action_type: str,
    context: str,
    path: str | None = None,
    tags: list[str] | None = None,
    agent_id: str | None = None,
) -> str:
    """
    Capture agent action context for memory storage.

    💡 Tip: Call this when you discover important patterns in code, make architectural
    decisions, or learn something worth remembering. Include the relevant context!

    Action types:
    - file_open: When you read an important file
    - file_edit: When you modify code
    - test_run: When tests execute with notable results
    - commit: When you commit changes (include diff context)
    - question: When you ask for help (include the problem context)
    - discovery: When you learn something interesting about the codebase

    Args:
        action_type: Type of action (file_open, file_edit, test_run, commit, question, discovery)
        context: Freeform context to remember
        path: File path if applicable
        tags: Additional tags to add
        agent_id: Agent identifier

    Returns:
        Memory ID of stored action context
    """
    # Map action types to memory types
    type_mapping = {
        "file_open": "concept",
        "file_edit": "code_pattern",
        "test_run": "lesson",
        "commit": "decision",
        "question": "concept",
        "discovery": "trick",
    }

    memory_type = type_mapping.get(action_type, "concept")

    # Build tags
    final_tags = [action_type, f"agent:{agent_id or 'unknown'}"]
    if tags:
        final_tags.extend(tags)

    return await upsertMemory(
        text=context,
        memory_type=memory_type,
        source=f"agent_action:{action_type}",
        tags=final_tags,
        path=path,
        agent_id=agent_id,
        retention_policy="auto-delete",
    )


@mcp.tool()
async def getMemorySystemPrompt() -> str:
    """
    Returns the memory system prompt for LLM injection.

    💡 Tip: Call this at session start to load memory usage guidelines into your context.
    This helps you understand when to store and retrieve memories effectively.

    Returns:
        System prompt for memory behavior
    """
    prompt_path = SCRIPT_DIR / "memory_system_prompt.md"
    if prompt_path.exists():
        return prompt_path.read_text()
    else:
        return """## Memory System Guidelines

You have access to a memory system for storing and retrieving important learnings.

### When to STORE:
- Code patterns: Useful idioms or solutions discovered
- Architectural decisions: Why a particular approach was chosen
- Coding tricks: Clever workarounds or unexpected solutions
- Plans: Project direction or roadmap information
- Lessons: Things that went wrong and should be avoided

### When to RETRIEVE:
- Before starting a new task, check relevant memories
- When stuck, search for similar problems others solved
- After errors, check if similar issues were previously encountered

### Quick Store:
upsertMemory(text="...", type="...", tags=[...])
"""


@mcp.tool()
async def reindexMemory(
    new_model: str = "BAAI/bge-m3",
    batch_size: int = 100,
) -> str:
    """
    Re-index all memories with a new embedding model.

    💡 Tip: Use when switching embedding models to re-encode all memories
    with the new model. This ensures consistent similarity calculations.

    Args:
        new_model: HuggingFace model name for new embeddings
        batch_size: Number of memories to process at a time

    Returns:
        Summary of reindexing operation
    """
    if not vector_store:
        return "Error: Qdrant client not initialized"
    gate = _require_admin("reindexMemory")
    if gate:
        return gate

    try:
        import asyncio
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading new model: {new_model}")
        model = await asyncio.to_thread(SentenceTransformer, new_model)

        test_embedding = (await asyncio.to_thread(model.encode, ["test"]))[0]
        new_dim = len(test_embedding)

        collection_info = vector_store.get_collection(COLLECTION_NAME)
        current_dim = collection_info.dim

        if new_dim != current_dim:
            return (
                f"Error: Dimension mismatch. Collection uses {current_dim}d vectors, "
                f"but model '{new_model}' produces {new_dim}d vectors. "
                f"Recreate the collection or use a compatible model."
            )

        # Get all points
        all_points = await asyncio.to_thread(scroll_all, COLLECTION_NAME)

        total = len(all_points)
        logger.info(f"Reindexing {total} memories with {new_model}")

        # Process in batches
        for i in range(0, total, batch_size):
            batch = all_points[i:i + batch_size]
            points_to_update = []

            for point in batch:
                text = point.payload.get("text", "")
                if not text and point.payload.get("artifact_key"):
                    # Artifact-backed memory: re-embed from the full text
                    # (falls back to the preview on fetch failure).
                    text, _warning = await _rehydrate_payload_text(point.payload)
                if text:
                    # M3 (review 2026-10-24): encode off the event loop — a
                    # large store used to stall every concurrent call.
                    new_embedding = (await asyncio.to_thread(
                        model.encode, [text]))[0].tolist()
                    # Merge metadata into existing payload to avoid data loss
                    updated_payload = dict(point.payload)
                    updated_payload["embedding_model"] = new_model
                    updated_payload["reindexed_at"] = get_now_iso()
                    points_to_update.append(PointStruct(
                        id=str(point.id),
                        vector=new_embedding,
                        payload=updated_payload,
                    ))

            if points_to_update:
                vector_store.upsert(
                    COLLECTION_NAME,
                    points_to_update,
                )

            logger.info(f"Reindexed batch {i // batch_size + 1}/{(total + batch_size - 1) // batch_size}")

        return f"Reindexed {total} memories with model {new_model}"

    except Exception as e:
        logger.error(f"Reindex failed: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def auditTrail(
    memory_id: str,
    limit: int = 10,
) -> str:
    """
    Get audit trail for a memory (retrieval history).

    💡 Tip: Check this when investigating why a memory was retrieved or
    to debug memory behavior and access patterns.

    Args:
        memory_id: UUID of the memory
        limit: Maximum number of history entries

    Returns:
        Audit trail information
    """
    if not vector_store:
        return "Error: Qdrant client not initialized"

    try:
        results = vector_store.retrieve(
            COLLECTION_NAME,
            [memory_id],
            with_payload=True,
        )

        if not results:
            return f"Memory not found: {memory_id}"

        payload = results[0].payload
        # F10: owner scoping — don't expose another user's memory audit trail.
        if not _owner_visible(payload):
            return f"Memory not found: {memory_id}"

        output = f"""Audit Trail for Memory: {memory_id}
========================================

Created: {payload.get('created_at', 'unknown')}
Last Accessed: {payload.get('last_accessed', 'never')}
Usage Count: {payload.get('usage_count', 0)}
Retention Policy: {payload.get('retention_policy', 'unknown')}
Sensitivity: {payload.get('sensitivity', 'unknown')}
"""

        provenance = payload.get("provenance", {})
        if provenance and isinstance(provenance, dict):
            history = provenance.get("history", [])
            if history:
                output += f"\nProvenance History ({len(history)} entries):\n"
                for i, entry in enumerate(history[:limit], 1):
                    output += f"\n{i}. {entry.get('timestamp', 'unknown')}\n"
                    output += f"   Source: {entry.get('source', 'unknown')}\n"
                    if entry.get('model_version'):
                        output += f"   Model: {entry.get('model_version')}\n"
                    if entry.get('confidence'):
                        output += f"   Confidence: {entry.get('confidence')}\n"
                    if entry.get('notes'):
                        output += f"   Notes: {entry.get('notes')}\n"

        return output

    except Exception as e:
        logger.error(f"Audit trail failed: {e}")
        return f"Error: {str(e)}"


@mcp.tool()
async def mergeDuplicates(
    threshold: float = 0.95,
    dry_run: bool = True,
    force: bool = False,
) -> str:
    """
    Find and merge duplicate memories based on similarity threshold.

    💡 Tip: Use when memory count grows large and you want to consolidate
    redundant entries. Set threshold to control how similar memories must be
    to be merged (0-1, higher = stricter matching).

    Similarity prefers cosine over the already-stored embedding vectors (so
    paraphrases with identical meaning are caught); pairs where either vector
    is missing fall back to word-level Jaccard overlap. No new embeddings
    are computed.

    P4 guards: fingerprint skip for unchanged stores (same threshold only),
    shrunken-store reads require force=true, and a destructive pass merging
    away more than max(MEMORY_TIDY_MAX_DROP_ABS, _FRAC·N) memories is refused.

    Args:
        threshold: Similarity threshold for duplicates (0-1, default: 0.95)
        dry_run: If True, only report what would be merged
        force: Run even when the fingerprint/shrink guards would skip or block

    Returns:
        Summary of merge operation
    """
    if not vector_store:
        return "Error: Qdrant client not initialized"
    gate = _require_admin("mergeDuplicates")
    if gate:
        return gate

    try:
        from collections import defaultdict

        # Get all memories, stored vectors included so duplicate detection can
        # use cosine similarity (LOW-4); points without vectors degrade to the
        # word-Jaccard fallback per pair.
        all_points = list(vector_store.iter_all(COLLECTION_NAME, with_vectors=True))

        # --- P4 guards ----------------------------------------------------
        params_fp = params_fingerprint(threshold=threshold)
        pre_fp = current_fingerprint(all_points)
        state = load_state()
        if not force and state.get("fp") == pre_fp and state.get("params_fp") == params_fp:
            _recall_stats["tidy_skip_count"] += 1
            return ("No memories changed since the last merge pass (fingerprint match) — "
                    "nothing to do. Use force=true to run anyway.")
        suspicious = shrink_suspicious(int(state.get("count") or 0), len(all_points))
        if not force and suspicious:
            return (f"Refusing to run: store holds {len(all_points)} memories but the last "
                    f"pass recorded {state.get('count')} — a shrunken read is suspected "
                    f"(degraded scroll or a wipe outside this tool). Verify and retry with "
                    f"force=true. (Tunable via MEMORY_TIDY_MAX_DROP_ABS / _FRAC.)")

        # Rehydrate texts up front so artifact-backed memories compare on
        # their full text (falls back to text_preview on fetch failure).
        texts: dict[str, str] = {}
        artifact_keys: dict[str, str | None] = {}
        for point in all_points:
            pid = str(point.id)
            text, _warning = await _rehydrate_payload_text(point.payload)
            texts[pid] = text
            artifact_keys[pid] = point.payload.get("artifact_key")

        # Group by type and compute similarity
        groups = defaultdict(list)
        for point in all_points:
            mtype = point.payload.get("memory_type", "unknown")
            groups[mtype].append(point)

        merged_count = 0
        to_delete = []
        already_marked = set()
        method_counts = defaultdict(int)  # similarity method -> scored pairs
        skipped_cross_owner = 0

        for mtype, points in groups.items():
            for i, p1 in enumerate(points):
                if str(p1.id) in already_marked:
                    continue
                for p2 in points[i+1:]:
                    if str(p2.id) in already_marked:
                        continue
                    # E3/P1 owner scoping: never merge across owners — identical
                    # text from two users is two memories, not a duplicate.
                    if not mergeable_owners(p1.payload, p2.payload):
                        skipped_cross_owner += 1
                        continue
                    # Compare similarity (LOW-4): cosine over stored embedding
                    # vectors when both are available, word-level Jaccard
                    # otherwise. Never computes new embeddings.
                    result = similarity_with_fallback(
                        p1.vector,
                        p2.vector,
                        texts[str(p1.id)],
                        texts[str(p2.id)],
                    )
                    if result is None:
                        continue

                    overlap, method = result
                    method_counts[method] += 1

                    if overlap >= threshold:
                        # Keep the one with more usage
                        usage1 = p1.payload.get("usage_count", 0)
                        usage2 = p2.payload.get("usage_count", 0)

                        loser = str(p1.id if usage1 < usage2 else p2.id)
                        to_delete.append(loser)
                        already_marked.add(loser)
                        merged_count += 1

        # Breakdown of which similarity method scored the compared pairs,
        # cosine first (preferred), e.g. "12 cosine + 3 jaccard".
        breakdown = " + ".join(
            f"{method_counts[m]} {m}" for m in ("cosine", "jaccard") if method_counts[m]
        )
        method_line = f"\nSimilarity methods: {breakdown}" if breakdown else ""
        owner_line = f"\nCross-owner pairs skipped: {skipped_cross_owner}" if skipped_cross_owner else ""

        if dry_run:
            note = (f"\n⚠ Store shrank vs the last pass ({state.get('count')} → {len(all_points)}) — "
                    f"this view may be degraded; the destructive pass will require force=true."
                    ) if suspicious else ""
            return (
                f"Would merge {merged_count} duplicate pairs\n"
                f"Would delete {len(to_delete)} memories{method_line}{owner_line}{note}"
            )
        else:
            allowed = max_drop(len(all_points))
            if len(to_delete) > allowed:
                return (f"Refusing to merge away {len(to_delete)} of {len(all_points)} memories — "
                        f"that exceeds the over-deletion floor ({allowed}). Raise the "
                        f"threshold, or adjust MEMORY_TIDY_MAX_DROP_ABS/_FRAC if this is "
                        f"expected. Nothing was deleted.")
            if to_delete:
                delete_ids = list(set(to_delete))
                # Remove artifact sidecars of the merged-away losers first
                # (no orphaned blobs).
                for memory_id in delete_ids:
                    await _delete_artifact_key(artifact_keys.get(memory_id))
                vector_store.delete(
                    COLLECTION_NAME,
                    ids=delete_ids,
                )
            survivors = [p for p in all_points if str(p.id) not in set(to_delete)]
            save_state(current_fingerprint(survivors), len(survivors), params_fp)
            return f"Merged {merged_count} duplicate pairs, deleted {len(to_delete)} memories{method_line}{owner_line}"

    except Exception as e:
        logger.error(f"Merge duplicates failed: {e}")
        return f"Error: {str(e)}"


# ============================================================================
# FEF V3 Extensions
# ============================================================================

fef_setup_done = False

def setup_fef_v3(registry=None):
    """Set up FEF V3 extensions for memorymcp."""
    global fef_setup_done

    if fef_setup_done:
        return

    if not FEF_V3_AVAILABLE:
        logger.warning("FEF V3 not available, skipping extension setup")
        fef_setup_done = True
        return None, None, None

    def get_memory_stats(params: dict) -> dict:
        """Data source: Get memory system statistics."""
        try:
            info = vector_store.get_collection(COLLECTION_NAME)
            total = info.points_count
            return {
                "collection": COLLECTION_NAME,
                "total_memories": total,
                "status": "operational"
            }
        except Exception as e:
            return {
                "collection": COLLECTION_NAME,
                "total_memories": 0,
                "status": f"error: {e}"
            }

    from memory_core import MemoryType

    custom_extensions = [
        Extension(
            name="memory_stats",
            ext_type=ExtensionType.DATA_SOURCE,
            schema={
                "input": {"type": "object", "properties": {}},
                "output": {"type": "object"}
            },
            handler=get_memory_stats,
            metadata={"description": "Memory system statistics", "category": "metrics"}
        ),
        Extension(
            name="list_memory_types",
            ext_type=ExtensionType.DATA_SOURCE,
            schema={
                "input": {"type": "object", "properties": {}},
                "output": {"type": "object"}
            },
            handler=lambda params: {"types": [t.value for t in MemoryType]},
            metadata={"description": "List available memory types", "category": "info"}
        ),
    ]

    mgmt_port = int(os.environ.get("MCP_MGMT_PORT", MGMT_PORT))

    if registry is not None:
        # Use launcher's registry
        fef_registry = registry
        fef_manager = ToolExtensionManager(TOOL_NAME)
        register_common_extensions(TOOL_NAME, fef_registry, fef_manager)
        for ext in custom_extensions:
            fef_registry.register(TOOL_NAME, ext)
        fef_http_server = None
        logger.info(f"[{TOOL_NAME}] FEF V3 registered with launcher's registry")
    else:
        # Standalone mode
        fef_manager, fef_registry, fef_http_server = setup_tool_extensions(
            tool_name=TOOL_NAME,
            mgmt_port=mgmt_port,
            custom_extensions=custom_extensions
        )
        logger.info(f"[{TOOL_NAME}] FEF V3 standalone mode on port {mgmt_port}")

    fef_setup_done = True
    return fef_manager, fef_registry, fef_http_server


# The launcher's server_manager calls `setup_extensions` by name on the
# fastmcp module (hasattr check); seekmcp/ragmcp define it under that name.
setup_extensions = setup_fef_v3