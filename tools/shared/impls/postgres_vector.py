"""
PostgresVectorStore — VectorStore backed by PostgreSQL + pgvector extension.

Phase 3 of the backend abstraction plan.

Requires:
- PostgreSQL 12+ (for tsvector GENERATED ... STORED)
- pgvector extension installed on the server
"""
from __future__ import annotations

import json
import logging
import re
from typing import Iterator, Iterable, Any

from shared.store_models import (
    PointStruct, ScoredPoint, Filter, FieldCondition,
    MatchValue, MatchText, MatchAny, MatchContains, Range,
    CollectionInfo, SparseVector,
)

logger = logging.getLogger(__name__)

_IDENTIFIER_SAFE = re.compile(r"^[A-Za-z0-9_]+$")


def _s(name: str) -> str:
    """Sanitize a collection name for use as an SQL identifier.

    Port of the turso_vector sanitizer (audit 2026-10-01 P1-4): identifiers
    cannot be parameterized, so anything that would not be a bareword after
    separator normalization raises instead of reaching the SQL text.
    """
    cleaned = name.replace("-", "_").replace(".", "_").replace("/", "_")
    if not cleaned or not _IDENTIFIER_SAFE.match(cleaned):
        raise ValueError(
            f"invalid collection name {name!r}: after -/._ normalization "
            "identifiers may contain only letters, digits, underscores")
    return cleaned



class PostgresVectorStore:
    """VectorStore backed by PostgreSQL + pgvector."""

    def __init__(self, dsn: str):
        from psycopg_pool import ConnectionPool
        from psycopg.rows import dict_row
        self._pool = ConnectionPool(
            conninfo=dsn, min_size=1, max_size=5,
            kwargs={"row_factory": dict_row}, open=False,
        )
        self._pool.open(wait=True)
        # Ensure pgvector extension
        with self._pool.connection() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            # R6: PG 12+ check
            ver = conn.execute("SELECT current_setting('server_version_num')::int AS v").fetchone()
            if ver and ver["v"] < 120000:
                raise RuntimeError(f"PostgresVectorStore requires PG 12+ (have {ver['v']})")

    def _schema_sql(self, name: str, dim: int) -> str:
        # tsvector is built from the first non-null text payload key. memorymcp
        # uses "text", ragmcp uses "codeChunk" — coalesce both so lexical search
        # works for either tool without a re-index.
        return f"""
            CREATE TABLE IF NOT EXISTS vec_{name} (
                id          TEXT PRIMARY KEY,
                embedding   vector({dim}),
                payload     JSONB,
                search_vector tsvector GENERATED ALWAYS AS (
                    to_tsvector('english', coalesce(payload->>'text', payload->>'codeChunk', payload->>'content', ''))
                ) STORED,
                created_at  TIMESTAMPTZ DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS idx_{name}_embedding
                ON vec_{name} USING hnsw (embedding vector_cosine_ops);
            CREATE INDEX IF NOT EXISTS idx_{name}_search
                ON vec_{name} USING gin (search_vector);
        """

    # ------------------------------------------------------------------
    # Collection lifecycle
    # ------------------------------------------------------------------

    def _ensure_map_table(self) -> None:
        """Create the collection-name mapping table (sanitized -> original)."""
        with self._pool.connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS _vec_collection_map (
                    sanitized TEXT PRIMARY KEY,
                    original  TEXT NOT NULL
                )
            """)

    def _store_name_mapping(self, name: str) -> None:
        """Record the original collection name alongside the sanitized one."""
        self._ensure_map_table()
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO _vec_collection_map (sanitized, original) VALUES (%s, %s) "
                "ON CONFLICT (sanitized) DO UPDATE SET original = excluded.original",
                (_s(name), name),
            )

    def _lookup_original_name(self, sanitized: str) -> str:
        """Reverse-lookup the original collection name from a sanitized table name."""
        self._ensure_map_table()
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT original FROM _vec_collection_map WHERE sanitized = %s",
                (sanitized,)
            ).fetchone()
        return row["original"] if row else sanitized

    def ensure_collection(
        self, name: str, *,
        dense_dim: int | None = None,
        sparse: bool = False,
        distance: str = "Cosine",
    ) -> None:
        original_name = name  # record BEFORE _s() sanitizes it
        name = _s(name)
        self._store_name_mapping(original_name)
        if dense_dim is None:
            # Sparse-only: use tsvector for full-text, no dense vector.
            # Coalesce text/codeChunk/content so both memorymcp and ragmcp index.
            with self._pool.connection() as conn:
                conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS vec_{name} (
                        id TEXT PRIMARY KEY,
                        payload JSONB,
                        search_vector tsvector GENERATED ALWAYS AS (
                            to_tsvector('english', coalesce(payload->>'text', payload->>'codeChunk', payload->>'content', ''))
                        ) STORED
                    );
                    CREATE INDEX IF NOT EXISTS idx_{name}_search
                        ON vec_{name} USING gin (search_vector);
                """)
            return

        # Dense or hybrid
        with self._pool.connection() as conn:
            conn.execute(self._schema_sql(name, dense_dim))

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def upsert(self, collection: str, points: list[PointStruct]) -> None:
        collection = _s(collection)
        with self._pool.connection() as conn:
            for p in points:
                vec_str = _serialize_vector(p.vector)
                payload_json = json.dumps(p.payload or {})
                conn.execute(f"""
                    INSERT INTO vec_{collection} (id, embedding, payload)
                    VALUES (%s, %s::vector, %s::jsonb)
                    ON CONFLICT (id) DO UPDATE SET
                        embedding = EXCLUDED.embedding,
                        payload = EXCLUDED.payload
                """, (str(p.id), vec_str, payload_json))

    def set_payload(self, collection: str, payload: dict, *, ids: list[str]) -> None:
        collection = _s(collection)
        """Merge new payload keys into existing payloads (matches Qdrant semantics).

        jsonb `||` merges top-level keys: keys in `payload` overwrite/add to the
        stored payload; keys absent from `payload` are preserved. Callers like
        queryMemory pass partial payloads (e.g. {"usage_count": N}) expecting
        the rest of the payload to survive.
        """
        payload_json = json.dumps(payload)
        with self._pool.connection() as conn:
            conn.execute(
                f"UPDATE vec_{collection} SET payload = payload || %s::jsonb WHERE id = ANY(%s)",
                (payload_json, ids),
            )

    def delete(self, collection: str, *,
               ids: list[str] | None = None,
               filter: Filter | None = None) -> None:
        collection = _s(collection)
        with self._pool.connection() as conn:
            if ids:
                conn.execute(
                    f"DELETE FROM vec_{collection} WHERE id = ANY(%s)",
                    (ids,),
                )
            elif filter:
                where, params = _filter_to_sql(filter)
                if where:
                    conn.execute(f"DELETE FROM vec_{collection} WHERE {where}", tuple(params))

    def delete_collection(self, name: str) -> None:
        name = _s(name)
        with self._pool.connection() as conn:
            conn.execute(f"DROP TABLE IF EXISTS vec_{name}")

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def query_dense(self, collection: str, vec: list[float], *,
                    limit: int = 10, filter: Filter | None = None,
                    using: str | None = None) -> list[ScoredPoint]:
        collection = _s(collection)
        vec_str = _serialize_vector(vec)
        where, params = _filter_to_sql(filter)
        # F25 (review 2026-12-03): skip vectorless rows, mirroring turso's
        # vec_present guard. The column is fixed-dim vector(dim), so only NULL is
        # possible here — do NOT compare against '[]'::vector (0-dim), which would
        # itself raise a dimension-mismatch error on every query.
        vec_present = "embedding IS NOT NULL"
        where_clause = f"WHERE {vec_present}" + (f" AND ({where})" if where else "")
        # Placeholder order is textual: similarity-vec, [filter...], order-vec,
        # limit. (Review 2026-10-24 S2: the old list dropped the filter params
        # after LIMIT and carried a 4th placeholder the list never bound —
        # psycopg ProgrammingError on every call.)
        all_params = [vec_str] + params + [vec_str, limit]
        with self._pool.connection() as conn:
            rows = conn.execute(f"""
                SELECT id, payload,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM vec_{collection}
                {where_clause}
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """, tuple(all_params)).fetchall()
        results = []
        for row in rows:
            results.append(ScoredPoint(
                id=str(row["id"]),
                score=float(row["similarity"]),
                payload=row["payload"] or {},
            ))
        return results

    def query_sparse(self, collection: str, sparse: SparseVector, *,
                     limit: int = 10, filter: Filter | None = None,
                     query_text: str | None = None) -> list[ScoredPoint]:
        collection = _s(collection)
        """Lexical search via the tsvector index.

        Prefers ``query_text`` (run through ``websearch_to_tsquery`` so callers
        can pass a plain phrase) since integer ``sparse.indices`` are process-local
        hashes that cannot be turned back into terms. Without ``query_text`` we
        fall back to synthetic terms which typically match nothing.
        """
        tsquery_term, tsquery_sql = _build_tsquery(query_text, sparse)
        where, params = _filter_to_sql(filter)
        where_clause = f"AND {where}" if where else ""
        # Textual placeholder order: ts_rank q, @@ q, [filter...], limit
        # (S2: filter params used to land after LIMIT).
        all_params = [tsquery_term, tsquery_term] + params + [limit]
        with self._pool.connection() as conn:
            rows = conn.execute(f"""
                SELECT id, payload, ts_rank(search_vector, {tsquery_sql}) AS score
                FROM vec_{collection}
                WHERE search_vector @@ {tsquery_sql}
                {where_clause}
                ORDER BY score DESC
                LIMIT %s
            """, tuple(all_params)).fetchall()
        return [ScoredPoint(
            id=str(row["id"]),
            score=float(row["score"]),
            payload=row["payload"] or {},
        ) for row in rows]

    def query_hybrid(self, collection: str, dense: list[float],
                     sparse: SparseVector, *, limit: int = 10,
                     filter: Filter | None = None,
                     query_text: str | None = None) -> list[ScoredPoint]:
        collection = _s(collection)
        vec_str = _serialize_vector(dense)
        tsquery_term, tsquery_sql = _build_tsquery(query_text, sparse)
        where, params = _filter_to_sql(filter)
        where_clause = f"AND {where}" if where else ""
        # Textual placeholder order: similarity-vec, ts_rank q, @@ q,
        # [filter...], limit (S2: the old list bound a phantom second vec and
        # pushed filter params past LIMIT).
        all_params = [vec_str, tsquery_term, tsquery_term] + params + [limit]
        with self._pool.connection() as conn:
            rows = conn.execute(f"""
                SELECT id, payload,
                    (1 - (embedding <=> %s::vector)) * 0.5 +
                    ts_rank(search_vector, {tsquery_sql}) * 0.5 AS combined
                FROM vec_{collection}
                WHERE search_vector @@ {tsquery_sql}
                {where_clause}
                ORDER BY combined DESC
                LIMIT %s
            """, tuple(all_params)).fetchall()
        return [ScoredPoint(
            id=str(row["id"]),
            score=float(row["combined"]),
            payload=row["payload"] or {},
        ) for row in rows]

    def retrieve(self, collection: str, ids: list[str], *,
                 with_payload: bool = True, with_vectors: bool = False) -> list[PointStruct]:
        collection = _s(collection)
        with self._pool.connection() as conn:
            cols = "id, payload" + (", embedding" if with_vectors else "")
            rows = conn.execute(
                f"SELECT {cols} FROM vec_{collection} WHERE id = ANY(%s)",
                (ids,),
            ).fetchall()
        results = []
        for row in rows:
            vec = None
            if with_vectors and row.get("embedding") is not None:
                try:
                    vec = [float(x) for x in str(row["embedding"]).strip("[]").split(",")]
                except Exception:
                    pass
            results.append(PointStruct(
                id=str(row["id"]),
                vector=vec or [],
                payload=row["payload"] if with_payload else None,
            ))
        return results

    def scroll(self, collection: str, *, limit: int = 1000, offset=None,
               with_payload: bool = True,
               filter: Filter | None = None,
    ) -> tuple[list[PointStruct], Any]:
        collection = _s(collection)
        where, params = _filter_to_sql(filter)
        where_clause = f"WHERE {where}" if where else ""
        offset_clause = f"OFFSET {int(offset)}" if offset is not None else ""
        # R4 (review 2026-11-11): LIMIT/OFFSET are f-string-interpolated ints
        # here — the old extra `[limit]` bind param made psycopg count one
        # placeholder more than supplied and scroll() failed on EVERY call.
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT id, payload FROM vec_{collection} {where_clause} "
                f"ORDER BY id LIMIT {int(limit)} {offset_clause}",
                tuple(params),
            ).fetchall()
        results = [
            PointStruct(id=str(r["id"]), vector=[], payload=r["payload"] if with_payload else None)
            for r in rows
        ]
        # R4 (review 2026-11-11): offset can be None on the FIRST page — the
        # old `int(offset) + len(results)` raised TypeError here, so after the
        # placeholder-count fix the very first scroll page still failed.
        next_offset = ((offset or 0) + len(results)) if results else None
        return results, next_offset

    def get_collection(self, name: str) -> CollectionInfo:
        name = _s(name)
        with self._pool.connection() as conn:
            # F18 (review 2026-12-03): match the qdrant/turso "doesn't exist"
            # STRING CONTRACT. Querying vec_{name} directly let psycopg raise
            # UndefinedTable ("relation ... does not exist"), which ragmcp's
            # auto-create path (matches "doesn't exist"/"Not found") did not
            # recognise — so index_code could not create a new collection on
            # PG-vector combos. Probe existence first and raise the contract
            # ValueError.
            exists = conn.execute(
                "SELECT to_regclass(%s) IS NOT NULL AS ok", (f"vec_{name}",)
            ).fetchone()
            if not exists or not exists["ok"]:
                raise ValueError(f"Collection '{name}' doesn't exist")
            count_row = conn.execute(f"SELECT COUNT(*) AS c FROM vec_{name}").fetchone()
            dim_row = conn.execute(
                f"SELECT vector_dims(embedding) AS d FROM vec_{name} WHERE embedding IS NOT NULL LIMIT 1"
            ).fetchone()
            sparse_row = conn.execute(
                f"SELECT 1 FROM information_schema.columns "
                f"WHERE table_name = 'vec_{name}' AND column_name = 'search_vector'"
            ).fetchone()
        return CollectionInfo(
            name=name,
            points_count=count_row["c"] if count_row else 0,
            named_vectors={"": dim_row["d"]} if dim_row and dim_row["d"] else {},
            has_sparse=bool(sparse_row),
            distance="Cosine",
        )

    def list_collections(self) -> list[str]:
        """Return ORIGINAL collection names (reverse-mapped from sanitized
        table names — F3, review 2026-10-24: the stripped-table-name return
        broke lane enumeration on this combo, since lanes.is_lane_name()
        matches on the original name)."""
        self._ensure_map_table()
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_name LIKE 'vec\\_%' AND table_schema = 'public' "
                "AND table_name NOT LIKE '%\\_fts' AND table_name != '_vec_collection_map'"
            ).fetchall()
            result = []
            for r in rows:
                sanitized = r["table_name"][4:]  # strip "vec_" prefix
                row = conn.execute(
                    "SELECT original FROM _vec_collection_map WHERE sanitized = %s",
                    (sanitized,)
                ).fetchone()
                result.append(row["original"] if row else sanitized)
        return result

    # ------------------------------------------------------------------
    # Migration (R1: default with_vectors=False)
    # ------------------------------------------------------------------

    def iter_all(self, collection: str, *, with_vectors: bool = False) -> Iterator[PointStruct]:
        # Eager sanitize: this method is a generator, so a guard inside the
        # body would only run on first iteration — after the caller may have
        # already chained it into other work.
        collection = _s(collection)
        return self._iter_all(collection, with_vectors=with_vectors)

    def _iter_all(self, collection: str, *, with_vectors: bool = False) -> Iterator[PointStruct]:
        cols = "id, payload" + (", embedding" if with_vectors else "")
        with self._pool.connection() as conn:
            cursor = conn.execute(
                f"SELECT {cols} FROM vec_{collection} ORDER BY id"
            )
            while True:
                batch = cursor.fetchmany(100)
                if not batch:
                    break
                for row in batch:
                    vec = None
                    if with_vectors and row.get("embedding") is not None:
                        try:
                            vec = [float(x) for x in str(row["embedding"]).strip("[]").split(",")]
                        except Exception:
                            pass
                    yield PointStruct(
                        id=str(row["id"]),
                        vector=vec or [],
                        payload=row["payload"],
                    )

    def bulk_upsert(self, collection: str, points: Iterable[PointStruct]) -> int:
        collection = _s(collection)
        batch = list(points)
        if batch:
            self.upsert(collection, batch)
        return len(batch)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _serialize_vector(vec: list[float] | dict[str, list[float]]) -> str:
    """Serialize a vector for pgvector's vector type (S2)."""
    if isinstance(vec, list):
        return "[" + ",".join(str(x) for x in vec) + "]"
    # Named dense — extract first list
    for v in vec.values():
        if isinstance(v, list):
            return "[" + ",".join(str(x) for x in v) + "]"
    return "[]"


def _build_tsquery(query_text: str | None, sparse: SparseVector) -> tuple[str, str]:
    """Build a tsquery term + the SQL function that parses it.

    Returns ``(term, sql_expr)`` where ``sql_expr`` references the bound ``term``.
    Prefers ``websearch_to_tsquery`` on the raw ``query_text`` (plain-phrase
    friendly); falls back to synthetic ``xN`` terms from the integer sparse
    indices, which will rarely match real text.
    """
    if query_text:
        return query_text, "websearch_to_tsquery('english', %s)"
    # Fallback: synthetic terms from integer hashes (best-effort, usually empty)
    terms = " | ".join(f"x{i}" for i in (sparse.indices or [])[:10]) or "xnone"
    return terms, "to_tsquery('english', %s)"


def _filter_to_sql(f: Filter | None) -> tuple[str, list]:
    """Translate neutral Filter → SQL WHERE clause + params.

    S4 (review 2026-10-24): ``should`` conditions are NOT implemented on this
    backend — a should-only Filter silently produces an unfiltered query.
    """
    if f is None or (not f.must and not f.should and not f.must_not):
        return "", []
    if f.should:
        logger.warning(
            "should conditions dropped by the postgres backend"
            + (" — query ran UNFILTERED" if not f.must and not f.must_not
               else " (must/must_not still applied)")
            + ". should= is Qdrant-only; use must= for narrowing.")
    parts = []
    params: list = []
    for c in f.must:
        cond, cparams = _condition_to_sql(c)
        if cond:
            parts.append(cond)
            params.extend(cparams)
    for c in f.must_not:
        cond, cparams = _condition_to_sql(c)
        if cond:
            parts.append(f"NOT ({cond})")
            params.extend(cparams)
    return " AND ".join(parts), params


def _condition_to_sql(c: FieldCondition) -> tuple[str, list]:
    """Translate one FieldCondition to PG SQL."""
    key = c.key
    if c.range_:
        parts = []
        params = []
        for op, val, pg_op in [
            ("gt", c.range_.gt, ">"),
            ("gte", c.range_.gte, ">="),
            ("lt", c.range_.lt, "<"),
            ("lte", c.range_.lte, "<="),
        ]:
            if val is not None:
                parts.append(f"(payload->>%s)::float {pg_op} %s")
                params.extend([key, val])
        return " AND ".join(parts), params
    if c.match is None:
        return "", []
    if isinstance(c.match, MatchValue):
        return "payload->>%s = %s", [key, str(c.match.value)]
    if isinstance(c.match, MatchText):
        return "payload->>%s ILIKE %s", [key, f"%{c.match.text}%"]
    if isinstance(c.match, MatchAny):
        placeholders = ",".join(["%s"] * len(c.match.values))
        return f"payload->>%s IN ({placeholders})", [key, *[str(v) for v in c.match.values]]
    if isinstance(c.match, MatchContains):
        return "payload->%s ? %s", [key, c.match.value]
    return "", []
