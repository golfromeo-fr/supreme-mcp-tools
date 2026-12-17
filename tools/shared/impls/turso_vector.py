"""
TursoVectorStore — VectorStore implementation backed by Turso / libSQL.

Each "collection" maps to a per-collection table in libSQL:
  vec_{_s(name)} — stores dense VECTOR(dim) + payload JSON
  vec_{_s(name)}_fts — FTS5 sidecar for sparse/lexical search (via FTS5 on text_content)

Hybrid query: run query_dense + query_sparse, fuse with Python RRF.

Phase 3 of the backend abstraction plan.

S2 note: vectors serialize in the tight format "[0.1,0.2,0.3]" (no spaces —
json.dumps would emit "[0.1, 0.2, 0.3]", which some libSQL VECTOR parsers
reject). _parse_vector reads BOTH formats, so rows written before S2 (spaced)
keep working.
S3 note: query_sparse requires FTS query syntax — see _sparse_to_fts_query.
S4 note: bm25() returns negative scores — we negate so ScoredPoint.score is "higher = better" (S5 contract).
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Iterator, Iterable, Any

from shared.store_models import (
    PointStruct, ScoredPoint, Filter, FieldCondition,
    MatchValue, MatchText, MatchAny, MatchContains, Range,
    CollectionInfo, SparseVector,
)  # noqa: F401  (MatchText exported for completeness)
from shared.text_search_utils import escape_fts5_query as _escape_fts5_query

logger = logging.getLogger(__name__)

# Keys that are safe to interpolate into a JSON path ($.key) for json_set.
# Anything outside [A-Za-z_$][A-Za-z0-9_$]* can't be a bare path member and falls
# back to json_patch in set_payload. Only alphanumerics/underscore/dollar → no SQL
# or path injection is possible when interpolating into the statement.
_BAREWORD_KEY = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*$")


def _serialize_vector(vec: list[float]) -> str:
    """Serialize a vector for libSQL's VECTOR type (S2 — tight, no spaces).

    json.dumps would produce "[0.1, 0.2, 0.3]" (space after each comma);
    libSQL's VECTOR parser expects "[0.1,0.2,0.3]" and may reject the spaced
    form depending on the libSQL build. Elements are coerced via float() so
    ints and numpy scalars serialize with canonical Python-float repr.
    """
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _parse_vector(text: Any) -> list[float]:
    """Parse a stored VECTOR string back to list[float].

    Format-agnostic (S2 backward compat): accepts BOTH the tight format
    written by _serialize_vector ("[0.1,0.2,0.3]") and the legacy spaced
    format written by the original json.dumps-based writer
    ("[0.1, 0.2, 0.3]") — float() tolerates whitespace after the commas,
    so pre-S2 rows keep working. Returns [] for anything unparseable.
    """
    if not isinstance(text, str):
        return []
    try:
        return [float(x) for x in text.strip("[]").split(",") if x.strip()]
    except ValueError:
        return []


_IDENTIFIER_SAFE = re.compile(r"^[A-Za-z0-9_]+$")


def _s(name: str) -> str:
    """Sanitize a collection name for use as an SQL identifier.

    Identifiers cannot be parameterized, so replacement alone is not
    enough: anything that would not be a bareword after separator
    normalization raises instead of reaching the SQL text.
    """
    cleaned = name.replace("-", "_").replace(".", "_").replace("/", "_")
    if not cleaned or not _IDENTIFIER_SAFE.match(cleaned):
        raise ValueError(
            f"invalid collection name {name!r}: after -/._ normalization "
            "identifiers may contain only letters, digits, underscores")
    return cleaned


def _rrf_fuse(dense_hits: list[ScoredPoint], sparse_hits: list[ScoredPoint],
              limit: int = 10, k: int = 60) -> list[ScoredPoint]:
    """Reciprocal Rank Fusion — Python-side for hybrid queries."""
    scores: dict[str, float] = {}
    payloads: dict[str, dict] = {}
    for rank, hit in enumerate(dense_hits):
        scores[str(hit.id)] = scores.get(str(hit.id), 0) + 1.0 / (k + rank + 1)
        payloads[str(hit.id)] = hit.payload
    for rank, hit in enumerate(sparse_hits):
        scores[str(hit.id)] = scores.get(str(hit.id), 0) + 1.0 / (k + rank + 1)
        payloads[str(hit.id)] = hit.payload
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:limit]
    return [ScoredPoint(id=id, score=score, payload=payloads.get(id))
            for id, score in ranked]


class TursoVectorStore:
    """VectorStore backed by Turso / libSQL."""

    def __init__(self, url: str, auth_token: str | None = None):
        import libsql_experimental as libsql

        # Concurrency: single shared connection is safe — libsql_experimental's
        # C binding serializes statements via an internal mutex (stress-tested:
        # 4 threads x 50 ops = 200/200 correct, no lock errors). autocommit=True
        # keeps statements independent so threads don't block on implicit txns.
        # No threading.Lock needed (would only reduce throughput); see the note
        # in TursoSqlStore.__init__ for the full rationale.
        # HTTP (hrana) URLs die server-side on idle (STREAM_EXPIRED) and
        # libsql never reconnects — use the reconnecting wrapper (no-op for
        # local file: URLs). See tools/shared/impls/libsql_reconnect.py.
        from shared.impls.libsql_reconnect import connect_with_reconnect

        self._conn = connect_with_reconnect(url, auth_token)
        self._conn.autocommit = True
        # Detect vector support
        self._has_vector = self._detect_vector_support()
        self._has_hnsw = self._detect_hnsw()
        if not self._has_vector:
            logger.warning("libSQL VECTOR type not available — vector queries will fail")
        elif not self._has_hnsw:
            logger.warning("libSQL HNSW not available — vector queries will be O(N) brute-force")
        logger.info(f"TursoVectorStore initialized (url={url[:30]}..., vector={self._has_vector}, hnsw={self._has_hnsw})")

    def _detect_vector_support(self) -> bool:
        """Check if VECTOR column type is supported."""
        try:
            self._conn.execute("CREATE TABLE _probe_v (v VECTOR(1))")
            self._conn.execute("DROP TABLE _probe_v")
            return True
        except Exception:
            return False

    def _detect_hnsw(self) -> bool:
        """Check if HNSW index is supported."""
        if not self._has_vector:
            return False
        try:
            self._conn.execute("CREATE TABLE _probe_hnsw (v VECTOR(1))")
            self._conn.execute("CREATE INDEX _test_hnsw ON _probe_hnsw USING hnsw(v)")
            self._conn.execute("DROP TABLE _probe_hnsw")
            return True
        except Exception:
            # Clean up if any leftover
            try:
                self._conn.execute("DROP TABLE IF EXISTS _probe_hnsw")
            except Exception:
                pass
            return False

    # ------------------------------------------------------------------
    # Collection lifecycle
    # ------------------------------------------------------------------

    def _ensure_map_table(self) -> None:
        """Create the collection-name mapping table (sanitized -> original)."""
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS _vec_collection_map (
                sanitized TEXT PRIMARY KEY,
                original  TEXT NOT NULL
            )
        """)

    def _store_name_mapping(self, name: str) -> None:
        """Record the original collection name alongside the sanitized one."""
        self._ensure_map_table()
        self._conn.execute(
            "INSERT OR REPLACE INTO _vec_collection_map (sanitized, original) VALUES (?, ?)",
            (_s(name), name),
        )

    def _lookup_original_name(self, sanitized: str) -> str:
        """Reverse-lookup the original collection name from a sanitized table name."""
        self._ensure_map_table()
        row = self._conn.execute(
            "SELECT original FROM _vec_collection_map WHERE sanitized = ?", (sanitized,)
        ).fetchone()
        return row[0] if row else sanitized

    def ensure_collection(
        self, name: str, *,
        dense_dim: int | None = None,
        sparse: bool = False,
        distance: str = "Cosine",
    ) -> None:
        if dense_dim is not None:
            try:
                self._conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS vec_{_s(name)} (
                        id          TEXT PRIMARY KEY,
                        embedding   VECTOR({int(dense_dim)}),
                        payload     TEXT,
                        text_content TEXT,
                        created_at  TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                        updated_at  TEXT
                    )
                """)
            except Exception as e:
                err = str(e).lower()
                if "already exists" in err:
                    return
                # S6 (review 2026-10-24): the BLOB fallback is ONLY for a
                # build genuinely lacking the VECTOR type — the old catch-all
                # silently lost vector typing on ANY error (transient locks
                # included), and every later vector query then failed.
                vector_unsupported = self._has_vector is False or any(
                    marker in err for marker in
                    ("vector", "unknown datatype", "unsupported"))
                if not vector_unsupported:
                    raise RuntimeError(
                        f"ensure_collection('{name}', dense_dim={dense_dim}) "
                        f"failed and the BLOB fallback does not apply "
                        f"(VECTOR support IS available): {e}") from e
                logger.warning(
                    f"Collection '{name}' created with BLOB embedding — this "
                    "libSQL build lacks VECTOR support; vector queries will fail")
                # R17 (review 2026-11-11): the S6 fix deleted the BLOB DDL but
                # kept this message — on a build genuinely lacking VECTOR the
                # table was never created and every later upsert failed "no
                # such table". Degrade for real: BLOB storage, queries fail.
                self._conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS vec_{_s(name)} (
                        id          TEXT PRIMARY KEY,
                        embedding   BLOB,
                        payload     TEXT,
                        text_content TEXT,
                        created_at  TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                        updated_at  TEXT
                    )
                """)
        else:
            # No dense — FTS5-only collection
            self._conn.execute(f"""
                CREATE TABLE IF NOT EXISTS vec_{_s(name)} (
                    id          TEXT PRIMARY KEY,
                    payload     TEXT,
                    text_content TEXT
                )
            """)

        # Record the original -> sanitized mapping for list_collections
        self._store_name_mapping(name)

        if sparse:
            try:
                self._conn.execute(f"""
                    CREATE VIRTUAL TABLE IF NOT EXISTS vec_{_s(name)}_fts USING fts5(
                        text_content,
                        content='vec_{_s(name)}',
                        content_rowid='rowid',
                        tokenize='porter unicode61'
                    )
                """)
            except Exception as e:
                logger.debug(f"FTS5 sidecar creation failed: {e}")

        # HNSW index if supported
        if dense_dim is not None and self._has_hnsw:
            try:
                self._conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{_s(name)}_hnsw ON vec_{_s(name)} USING hnsw(embedding)")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def _fts_exists(self, collection: str) -> bool:
        """True when the FTS5 sidecar table for ``collection`` exists."""
        try:
            fts_check = self._conn.execute(
                f"SELECT name FROM sqlite_master WHERE type='table' AND name='vec_{_s(collection)}_fts'"
            ).fetchone()
            return bool(fts_check)
        except Exception:
            return False

    def upsert(self, collection: str, points: list[PointStruct]) -> None:
        fts_exists = self._fts_exists(collection)

        for p in points:
            payload_str = json.dumps(p.payload or {})
            # Index the searchable text. memorymcp payloads use "text"; ragmcp
            # payloads use "codeChunk". Fall through so the FTS5 sidecar is
            # populated for both tools.
            pl = p.payload or {}
            text_content = pl.get("text") or pl.get("codeChunk") or pl.get("content") or ""
            vec_str = ""
            if p.vector and isinstance(p.vector, list) and len(p.vector) > 0:
                vec_str = _serialize_vector(p.vector)
            elif p.vector and isinstance(p.vector, dict):
                for v in p.vector.values():
                    if isinstance(v, list):
                        vec_str = _serialize_vector(v)
                        break

            # R3 (review 2026-11-11): capture the OLD FTS row BEFORE the
            # upsert — external-content FTS5 keeps old terms in the doclist
            # unless a 'delete' replays them, so a re-upsert with CHANGED
            # text used to leave BOTH texts matching in the sparse lane.
            old_fts = None
            if fts_exists:
                old_fts = self._conn.execute(
                    f"SELECT rowid, text_content FROM vec_{_s(collection)} WHERE id = ?",
                    (str(p.id),),
                ).fetchone()

            self._conn.execute(f"""
                INSERT INTO vec_{_s(collection)} (id, embedding, payload, text_content)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    embedding = excluded.embedding,
                    payload = excluded.payload,
                    text_content = excluded.text_content,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
            """, (str(p.id), vec_str, payload_str, text_content))

            # FTS5 sync (only if sidecar exists): replay-delete the old text,
            # then index the new one at the same rowid.
            if fts_exists:
                if old_fts is not None and old_fts[1]:
                    self._conn.execute(
                        f"INSERT INTO vec_{_s(collection)}_fts(vec_{_s(collection)}_fts, rowid, text_content) VALUES ('delete', ?, ?)",
                        (old_fts[0], old_fts[1]),
                    )
                if text_content:
                    fts_row = old_fts or self._conn.execute(
                        f"SELECT rowid FROM vec_{_s(collection)} WHERE id = ?", (str(p.id),)
                    ).fetchone()
                    if fts_row is not None:
                        self._conn.execute(
                            f"INSERT INTO vec_{_s(collection)}_fts(rowid, text_content) VALUES (?, ?)",
                            (fts_row[0], text_content),
                        )

    def set_payload(self, collection: str, payload: dict, *, ids: list[str]) -> None:
        """Shallow top-level merge of ``payload`` into each point's payload.

        Matches Qdrant's native ``set_payload`` and PG's jsonb ``||``: keys
        present in ``payload`` overwrite the stored value at that top-level key
        (object values REPLACE wholesale — they are NOT deep-merged), while keys
        absent from ``payload`` are preserved. Callers like queryMemory rely on
        this to update a few fields (e.g. ``{"usage_count": N}``) without
        clobbering the rest.

        Implemented as a single atomic UPDATE. For bareword-safe keys (all real
        payload keys) we use ``json_set`` so each key's value is replaced in
        place — this keeps the merge atomic, so two concurrent cross-key
        ``set_payload`` calls on the same point can't lose a sibling key (a
        Python read-modify-write would). Keys that are not bareword-safe cannot
        be expressed as a JSON path and fall back to ``json_patch`` (atomic, but
        deep-merging — identical to shallow for the flat payloads we store).
        """
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)

        keys = list(payload.keys())
        if keys and all(_BAREWORD_KEY.match(k) for k in keys):
            expr = "payload"
            set_params = []
            for k in keys:
                expr = f"json_set({expr}, '$.{k}', json(?))"
                set_params.append(json.dumps(payload[k]))
            self._conn.execute(
                f"UPDATE vec_{_s(collection)} SET payload = {expr} WHERE id IN ({placeholders})",
                tuple(set_params + ids),
            )
        else:
            # Fallback for non-bareword keys: atomic deep-merge (== shallow for flat payloads)
            self._conn.execute(
                f"UPDATE vec_{_s(collection)} SET payload = json_patch(payload, ?) WHERE id IN ({placeholders})",
                (json.dumps(payload), *ids),
            )

    def delete(self, collection: str, *,
               ids: list[str] | None = None,
               filter: Filter | None = None) -> None:
        # R3 (review 2026-11-11): sync the FTS5 sidecar before the rows
        # vanish — deleting a point used to leave its terms in the doclist,
        # and rowid reuse then glued them onto UNRELATED new points in the
        # sparse lane.
        if self._fts_exists(collection):
            if ids:
                where_sql = f"id IN ({','.join('?' for _ in ids)})"
                where_params: tuple = tuple(ids)
            elif filter:
                where_sql, fparams = _filter_to_sql(filter, "payload")
                where_params = tuple(fparams)
            else:
                where_sql, where_params = "", ()
            if where_sql:
                doomed = self._conn.execute(
                    f"SELECT rowid, text_content FROM vec_{_s(collection)} WHERE {where_sql}",
                    where_params,
                ).fetchall()
                for drow in doomed:
                    if drow[1]:
                        self._conn.execute(
                            f"INSERT INTO vec_{_s(collection)}_fts(vec_{_s(collection)}_fts, rowid, text_content) VALUES ('delete', ?, ?)",
                            (drow[0], drow[1]),
                        )
        if ids:
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(
                f"DELETE FROM vec_{_s(collection)} WHERE id IN ({placeholders})",
                tuple(ids),
            )
        elif filter:
            where, params = _filter_to_sql(filter, "payload")
            if where:
                self._conn.execute(
                    f"DELETE FROM vec_{_s(collection)} WHERE {where}",
                    tuple(params),
                )

    def delete_collection(self, name: str) -> None:
        self._conn.execute(f"DROP TABLE IF EXISTS vec_{_s(name)}")
        self._conn.execute(f"DROP TABLE IF EXISTS vec_{_s(name)}_fts")

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def query_dense(self, collection: str, vec: list[float], *,
                    limit: int = 10, filter: Filter | None = None,
                    using: str | None = None) -> list[ScoredPoint]:
        vec_str = _serialize_vector(vec)
        where, filter_params = _filter_to_sql(filter, "payload")
        # Rows with no vector (e.g. the indexer's __collection_metadata__ point)
        # make vector_distance_cos raise "vectors must have the same length",
        # which fails the whole query. They are unmatchable anyway — skip them.
        vec_present = "embedding IS NOT NULL AND TRIM(embedding) != '' AND embedding != '[]'"
        where_clause = f"WHERE {vec_present}"
        if where:
            where_clause += f" AND {where}"
        all_params = [vec_str] + filter_params + [vec_str, limit]
        sql = f"""
                SELECT id, payload, vector_distance_cos(embedding, ?) AS d
                FROM vec_{_s(collection)}
                {where_clause}
                ORDER BY vector_distance_cos(embedding, ?)
                LIMIT ?
            """
        try:
            rows = self._conn.execute(sql, tuple(all_params)).fetchall()
        except Exception as e:
            logger.error(f"query_dense failed: {e}")
            return []
        results = []
        for row in rows:
            payload = json.loads(row[1]) if row[1] else {}
            # S5: ScoredPoint.score is similarity (higher = better); distance is negated
            results.append(ScoredPoint(id=str(row[0]), score=1.0 - row[2], payload=payload))
        return results

    def query_sparse(self, collection: str, sparse: SparseVector, *,
                     limit: int = 10, filter: Filter | None = None,
                     query_text: str | None = None) -> list[ScoredPoint]:
        """Lexical search via the FTS5 sidecar.

        Prefers ``query_text`` (a real FTS5 MATCH against indexed text) since the
        integer ``sparse.indices`` are process-local hashes that cannot match
        lexical tokens. Without ``query_text`` we fall back to the sparse terms,
        which will typically match nothing here — callers should always pass
        ``query_text`` when they have the raw query string.
        """
        fts_table = f"vec_{_s(collection)}_fts"
        base_table = f"vec_{_s(collection)}"

        # Build the FTS5 query string
        if query_text:
            fts_query = _escape_fts5_query(query_text)
        elif sparse.indices:
            # Fallback: integer hashes wrapped as phrases — rarely matches real tokens.
            fts_query = " OR ".join(f'"{i}"' for i in sparse.indices[:10])
        else:
            return []

        where, params = _filter_to_sql(filter, "v.payload")
        where_clause = f"AND {where}" if where else ""
        params = [fts_query] + params + [limit]
        try:
            rows = self._conn.execute(f"""
                SELECT v.id, v.payload, bm25({fts_table}) AS s
                FROM {fts_table}
                JOIN {base_table} v ON v.rowid = {fts_table}.rowid
                WHERE {fts_table} MATCH ?
                {where_clause}
                ORDER BY s
                LIMIT ?
            """, tuple(params)).fetchall()
        except Exception as e:
            logger.error(f"query_sparse failed: {e}")
            return []
        results = []
        for row in rows:
            raw_bm25 = row[2]
            # S4: bm25 returns NEGATIVE scores (lower = better match). Negate so
            # ScoredPoint.score is similarity (higher = better). A future libSQL
            # build returning positive bm25 would invert ranking — warn rather
            # than assert so we still return results.
            if raw_bm25 > 0:
                logger.warning(
                    "bm25 returned positive score (%s); expected <= 0 — ranking may be inverted",
                    raw_bm25,
                )
                score = raw_bm25
            else:
                score = -raw_bm25
            payload = json.loads(row[1]) if row[1] else {}
            results.append(ScoredPoint(id=str(row[0]), score=score, payload=payload))
        return results

    def query_hybrid(self, collection: str, dense: list[float],
                     sparse: SparseVector, *, limit: int = 10,
                     filter: Filter | None = None,
                     query_text: str | None = None) -> list[ScoredPoint]:
        dense_hits = self.query_dense(collection, dense, limit=limit * 2, filter=filter)
        sparse_hits = self.query_sparse(
            collection, sparse, limit=limit * 2, filter=filter, query_text=query_text,
        )
        return _rrf_fuse(dense_hits, sparse_hits, limit=limit)

    def retrieve(self, collection: str, ids: list[str], *,
                 with_payload: bool = True, with_vectors: bool = False) -> list[PointStruct]:
        placeholders = ",".join("?" for _ in ids)
        cols = "id, payload" + (", embedding" if with_vectors else "")
        rows = self._conn.execute(
            f"SELECT {cols} FROM vec_{_s(collection)} WHERE id IN ({placeholders})",
            tuple(ids),
        ).fetchall()
        results = []
        for row in rows:
            payload = json.loads(row[1]) if with_payload and row[1] else None
            vec = None
            if with_vectors and len(row) > 2 and row[2]:
                # Parse "[0.1,0.2,...]" (tight or legacy spaced) back to list[float]
                vec = _parse_vector(row[2]) or None
            results.append(PointStruct(id=str(row[0]), vector=vec or [], payload=payload))
        return results

    def scroll(self, collection: str, *, limit: int = 1000, offset=None,
               with_payload: bool = True,
               filter: Filter | None = None,
    ) -> tuple[list[PointStruct], Any]:
        """Paginated scan via rowid cursor.

        Returns ``next_offset`` = max rowid of this batch (or None when exhausted),
        so callers looping on offset retrieve every point. Returning None here
        (the old behaviour) silently truncated collections larger than ``limit``.
        """
        where, params = _filter_to_sql(filter, "payload")
        where_clause = f"WHERE {where}" if where else ""
        if offset is not None:
            where_clause += f" AND rowid > {int(offset)}" if where_clause else f"WHERE rowid > {int(offset)}"
        params.append(limit)
        try:
            rows = self._conn.execute(
                f"SELECT rowid, id, payload FROM vec_{_s(collection)} {where_clause} ORDER BY rowid LIMIT ?",
                tuple(params),
            ).fetchall()
        except Exception as e:
            logger.error(f"scroll failed: {e}")
            return [], None
        results = []
        max_rowid = 0
        for row in rows:
            if row[0] > max_rowid:
                max_rowid = row[0]
            payload = json.loads(row[2]) if with_payload and row[2] else None
            results.append(PointStruct(id=str(row[1]), vector=[], payload=payload))
        # Signal more pages iff we filled the batch
        next_offset = max_rowid if (results and len(results) >= limit) else None
        return results, next_offset

    def get_collection(self, name: str) -> CollectionInfo:
        # Contract parity with the qdrant impl: RAISE when the collection's
        # table does not exist. Swallowing the error here made memory_core's
        # ensure-at-init skip creation on a FRESH turso file (found live on
        # the first g1-pg ground boot: upsert then failed "no such table").
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            f"AND name='vec_{_s(name)}'"
        ).fetchone()
        if row is None:
            # "doesn't exist" wording is a STRING CONTRACT: ragmcp index_code
            # and get_collection_stats match this substring to take their
            # auto-create / not-found paths (qdrant client says the same)
            raise ValueError(f"Collection '{name}' doesn't exist")
        row = self._conn.execute(
            f"SELECT COUNT(*) FROM vec_{_s(name)}"
        ).fetchone()
        points_count = row[0] if row else 0

        # Try to get dimension from a sample vector
        dim = None
        try:
            row = self._conn.execute(
                f"SELECT embedding FROM vec_{_s(name)} "
                f"WHERE embedding IS NOT NULL AND TRIM(embedding) != '' AND embedding != '[]' LIMIT 1"
            ).fetchone()
            if row and row[0]:
                # Parse "[0.1,0.2,...]" (tight or legacy spaced) → count dims
                dim = len(_parse_vector(row[0])) or None
        except Exception:
            pass

        has_sparse = False
        try:
            fts_check = self._conn.execute(
                f"SELECT name FROM sqlite_master WHERE type='table' AND name='vec_{_s(name)}_fts'"
            ).fetchone()
            has_sparse = bool(fts_check)
        except Exception:
            pass

        return CollectionInfo(
            name=name,
            points_count=points_count,
            named_vectors={"": dim} if dim else {},
            has_sparse=has_sparse,
            distance="Cosine",
        )

    def list_collections(self) -> list[str]:
        """Return original collection names (reverse-mapped from sanitized table names)."""
        self._ensure_map_table()
        # Get sanitized names from sqlite_master, then look up originals
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'vec_%' "
            "AND name NOT LIKE '%_fts%' AND name != '_vec_collection_map'"
        ).fetchall()
        results = []
        for r in rows:
            sanitized = r[0][4:]  # strip "vec_" prefix
            results.append(self._lookup_original_name(sanitized))
        return results

    # ------------------------------------------------------------------
    # Migration (R1: default with_vectors=False)
    # ------------------------------------------------------------------

    def iter_all(self, collection: str, *, with_vectors: bool = False) -> Iterator[PointStruct]:
        cols = "id, payload" + (", embedding" if with_vectors else "")
        cursor = self._conn.execute(f"SELECT {cols} FROM vec_{_s(collection)}")
        while True:
            batch = cursor.fetchmany(100)
            if not batch:
                break
            for row in batch:
                payload = json.loads(row[1]) if row[1] else {}
                vec: list[float] = []
                if with_vectors and len(row) > 2 and row[2]:
                    # Parse "[0.1,0.2,...]" (tight or legacy spaced) → list[float]
                    vec = _parse_vector(row[2])
                yield PointStruct(id=str(row[0]), vector=vec, payload=payload)

    def bulk_upsert(self, collection: str, points: Iterable[PointStruct]) -> int:
        count = 0
        batch = []
        for p in points:
            batch.append(p)
            if len(batch) >= 100:
                self.upsert(collection, batch)
                count += len(batch)
                batch = []
        if batch:
            self.upsert(collection, batch)
            count += len(batch)
        return count

    def rebuild_sparse(self, collection: str) -> dict:
        """Ensure the FTS5 sidecar exists and (re)build it from stored text.

        Recovers collections whose ``text_content`` was never populated or
        whose sidecar was never created (e.g. imported dense-only before
        sparse support): text is re-extracted from the payload with the same
        key priority upsert uses, then the external-content FTS index is
        rebuilt from the content table. Idempotent.

        Returns {"points": total rows, "text_backfilled": rows recovered,
        "fts_rows": rows in the rebuilt index}.
        """
        base = f"vec_{_s(collection)}"
        fts = f"{base}_fts"

        empty_before = self._conn.execute(
            f"SELECT COUNT(*) FROM {base} WHERE text_content IS NULL OR text_content = ''"
        ).fetchone()[0]

        self._conn.execute(f"""
            UPDATE {base} SET text_content = COALESCE(
                NULLIF(json_extract(payload, '$.text'), ''),
                NULLIF(json_extract(payload, '$.codeChunk'), ''),
                NULLIF(json_extract(payload, '$.content'), ''),
                text_content)
            WHERE text_content IS NULL OR text_content = ''
        """)

        # ensure_collection no-ops on the existing base table, creates the
        # missing sidecar, and records the name mapping
        info = self.get_collection(collection)
        self.ensure_collection(collection, dense_dim=info.named_vectors.get("") or None,
                               sparse=True)

        # Canonical external-content rebuild — regenerates the whole index
        self._conn.execute(f"INSERT INTO {fts}({fts}) VALUES ('rebuild')")

        points = self._conn.execute(f"SELECT COUNT(*) FROM {base}").fetchone()[0]
        fts_rows = self._conn.execute(f"SELECT COUNT(*) FROM {fts}").fetchone()[0]
        return {"points": points, "text_backfilled": empty_before, "fts_rows": fts_rows}


# ---------------------------------------------------------------------------
# Filter translation helper
# ---------------------------------------------------------------------------

def _filter_to_sql(f: Filter | None, payload_col: str = "payload") -> tuple[str, list]:
    """Translate neutral Filter → SQL WHERE clause + params.

    Uses json_each for tag array containment (MatchContains).
    Uses json_extract for scalar field access.

    S4 (review 2026-10-24): ``should`` conditions are NOT implemented on this
    backend — a should-only Filter silently produces an unfiltered query.
    No live caller passes should= today; this warning marks the day one does.
    """
    if f is None or (not f.must and not f.should and not f.must_not):
        return "", []
    if f.should and not f.must and not f.must_not:
        logger.warning(
            "should-only Filter dropped by the turso backend — query ran "
            "UNFILTERED. should= is Qdrant-only; use must= for narrowing.")
    elif f.should:
        logger.warning(
            "should conditions dropped by the turso backend (must/must_not "
            "still applied). should= is Qdrant-only.")

    parts = []
    params: list = []

    for c in f.must:
        cond, cparams = _condition_to_sql(c, payload_col, negated=False)
        if cond:
            parts.append(cond)
            params.extend(cparams)

    for c in f.must_not:
        cond, cparams = _condition_to_sql(c, payload_col, negated=True)
        if cond:
            parts.append(f"NOT ({cond})")
            params.extend(cparams)

    return " AND ".join(parts), params


def _condition_to_sql(c: FieldCondition, payload_col: str, negated: bool) -> tuple[str, list]:
    """Translate one FieldCondition to SQL.

    Note: json path keys ($.{key}) are embedded directly in SQL — keys come from
    the application's payload schema, not from untrusted user input. The match
    VALUES are still parameterized.
    """
    key = c.key
    # Sanitize key for SQL embedding (strict ASCII bareword — str.isalnum()
    # alone admits Unicode letters like "café" into the json path).
    # F27 (review 2026-12-03): the old code returned ("", []) here, silently
    # DROPPING the condition — a `must` filter then ran UNFILTERED (fail-open).
    # Fail loudly instead so an untranslatable filter never widens results.
    if not re.fullmatch(r"[A-Za-z0-9_]+", key):
        raise ValueError(
            f"Unsupported Turso vector filter key {key!r}: must be an ASCII "
            "bareword ([A-Za-z0-9_]+)")

    if c.range_:
        parts = []
        params = []
        for val, op in [
            (c.range_.gt, ">"),
            (c.range_.gte, ">="),
            (c.range_.lt, "<"),
            (c.range_.lte, "<="),
        ]:
            if val is not None:
                parts.append(f"CAST(json_extract({payload_col}, '$.{key}') AS REAL) {op} ?")
                params.append(val)
        return " AND ".join(parts), params

    if c.match is None:
        return "", []

    if isinstance(c.match, MatchValue):
        return rf"CAST(json_extract({payload_col}, '$.{key}') AS TEXT) = ?", [str(c.match.value)]
    elif isinstance(c.match, MatchText):
        return rf"LOWER(CAST(json_extract({payload_col}, '$.{key}') AS TEXT)) LIKE LOWER(?)", [
            f"%{c.match.text}%"
        ]
    elif isinstance(c.match, MatchAny):
        placeholders = ",".join("?" for _ in c.match.values)
        return rf"CAST(json_extract({payload_col}, '$.{key}') AS TEXT) IN ({placeholders})", [
            *[str(v) for v in c.match.values]
        ]
    elif isinstance(c.match, MatchContains):
        return (rf"EXISTS (SELECT 1 FROM json_each(json_extract({payload_col}, '$.{key}')) WHERE value = ?)",
                [c.match.value])
    return "", []
