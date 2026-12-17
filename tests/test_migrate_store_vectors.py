"""Migration of named-vector collections (review 2026-12-03: F05, N2, N4).

Hermetic: qdrant-client's in-process engine + libSQL ``:memory:``. The real
``cmd_export`` / ``cmd_import`` / ``cmd_verify`` run against real store objects;
only ``_resolve_backend`` is swapped so no live backend is reached.

Why this file exists — every defect below passed the suite before, because no
test moved a hybrid / sparse collection through the migration tool:

  * F05  the sparse vector of a named-vector collection was exported as the
         STRING ``"indices=[0, 5] values=[0.5, 0.25]"`` (pydantic object under
         ``json.dumps(default=str)``) and the import then failed validation;
  * N2   a sparse-only point (``vector=[]``) was sent as ``{"dense": []}`` and
         the server rejected the upsert;
  * N4   a Turso/PG source reports ``has_sparse=true`` for its FTS lane but
         exports plain dense lists; the Qdrant destination was built as a
         named-vector collection and EVERY point was rejected ("Unnamed vectors
         are not allowed when a collection has named vectors") — the documented
         escape hatch ``pipe --from turso+turso --to postgres+qdrant``.
"""

import argparse
import json
import sys
import uuid
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_PATH = str(PROJECT_ROOT / "tools")     # the impls import as `shared.xxx`
if TOOLS_PATH not in sys.path:
    sys.path.insert(0, TOOLS_PATH)

pytest.importorskip("qdrant_client")

DIM = 4


def _uid(n: int) -> str:
    return str(uuid.UUID(int=n))


@pytest.fixture
def ms(monkeypatch):
    """The migration module, wired to never touch live backends or live state."""
    import shared.tidy_state
    import shared.migrate_store as ms
    # cmd_import clears the maintenance sidecar under ~/.config — not in a test.
    monkeypatch.setattr(shared.tidy_state, "clear_state", lambda: None)
    return ms


def _use(monkeypatch, ms, *, sql=None, vec=None):
    monkeypatch.setattr(ms, "_resolve_backend", lambda spec: (sql, vec))


def _export(ms, path, backend="none+qdrant"):
    ms.cmd_export(argparse.Namespace(backend=backend, out=str(path), progress_every=None))


def _import(ms, path, backend):
    ms.cmd_import(argparse.Namespace(backend=backend, **{"in": str(path)},
                                     progress_every=None, backup_before=False))


def _records(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if "_vec" in rec:
                out[rec["id"]] = rec
    return out


def _meta(path):
    return [json.loads(l)["_meta"] for l in Path(path).read_text().splitlines()
            if l.strip() and '"_meta"' in l][0]


@pytest.fixture
def qdrant():
    """Factory for QdrantVectorStore instances on separate in-process engines."""
    from qdrant_client import QdrantClient
    from shared.impls.qdrant_vector import QdrantVectorStore
    made = []

    def make():
        store = QdrantVectorStore(client=QdrantClient(":memory:"))
        made.append(store)
        return store

    yield make
    for s in made:
        s._client.close()


def _seed_hybrid(store, name):
    from shared.store_models import PointStruct, SparseVector
    store.ensure_collection(name, dense_dim=DIM, sparse=True)
    store.upsert(name, [
        PointStruct(id=_uid(1), vector=[0.9, 0.1, 0.1, 0.1], payload={"text": "both"},
                    sparse_vector=SparseVector(indices=[5, 6], values=[1.0, 0.7])),
        PointStruct(id=_uid(2), vector=[0.1, 0.9, 0.1, 0.1], payload={"text": "other"},
                    sparse_vector=SparseVector(indices=[5, 9], values=[1.0, 0.2])),
    ])


# --- F05: the sparse vector must survive the JSONL as data, not as a string ----


def test_export_writes_sparse_as_structured_json(ms, monkeypatch, qdrant, tmp_path):
    src = qdrant()
    _seed_hybrid(src, "hyb")
    _use(monkeypatch, ms, vec=src)
    out = tmp_path / "src.jsonl"
    _export(ms, out)

    rec = _records(out)[_uid(1)]
    # the bug: a str repr of the pydantic object, unparseable on import
    assert not isinstance(rec["vector"].get("sparse"), str), rec["vector"]
    assert rec["vector"]["sparse"] == {"indices": [5, 6], "values": [1.0, 0.7]}
    assert len(rec["vector"]["dense"]) == DIM


def test_hybrid_qdrant_to_qdrant_round_trip(ms, monkeypatch, qdrant, tmp_path):
    from shared.store_models import SparseVector
    src, dst = qdrant(), qdrant()
    _seed_hybrid(src, "hyb")
    out, again = tmp_path / "src.jsonl", tmp_path / "dst.jsonl"

    _use(monkeypatch, ms, vec=src)
    _export(ms, out)
    _use(monkeypatch, ms, vec=dst)
    _import(ms, out, "none+qdrant")
    _export(ms, again)

    src_recs, dst_recs = _records(out), _records(again)
    assert set(src_recs) == set(dst_recs)
    for pid, s in src_recs.items():
        d = dst_recs[pid]
        # like-for-like (both go through the same engine), dense must be intact
        assert d["vector"]["dense"] == pytest.approx(s["vector"]["dense"])
        assert d["vector"]["sparse"] == s["vector"]["sparse"]
        assert d["payload"] == s["payload"]

    # and the sparse lane is queryable on the destination: the point whose
    # sparse VALUES match exactly outranks the one sharing only an index
    hits = dst.query_sparse("hyb", SparseVector(indices=[5, 9], values=[1.0, 0.2]), limit=5)
    assert hits[0].id == _uid(2)
    assert hits[0].score > hits[1].score

    # cmd_verify agrees — and the check is not vacuous: an empty store fails it
    monkeypatch.setattr(ms, "_resolve_backend", lambda spec: (None, src if spec == "l" else dst))
    ms.cmd_verify(argparse.Namespace(left="l", right="r"))          # returns = parity
    monkeypatch.setattr(ms, "_resolve_backend", lambda spec: (None, src if spec == "l" else qdrant()))
    with pytest.raises(SystemExit) as e:
        ms.cmd_verify(argparse.Namespace(left="l", right="r"))
    assert e.value.code == 1


def test_sparse_only_qdrant_round_trip(ms, monkeypatch, qdrant, tmp_path):
    """N2 + F05: sparse-only collections carry ``vector=[]`` points."""
    from shared.store_models import PointStruct, SparseVector
    src, dst = qdrant(), qdrant()
    src.ensure_collection("sp", dense_dim=None, sparse=True)
    sparse = SparseVector(indices=[3, 4], values=[1.0, 0.5])
    src.upsert("sp", [PointStruct(id=_uid(7), vector=[], payload={"text": "a"}, sparse_vector=sparse)])
    out = tmp_path / "sp.jsonl"

    _use(monkeypatch, ms, vec=src)
    _export(ms, out)
    assert _meta(out)["dim"] is None and _meta(out)["has_sparse"] is True

    _use(monkeypatch, ms, vec=dst)
    _import(ms, out, "none+qdrant")          # N2: used to be rejected outright
    hits = dst.query_sparse("sp", sparse, limit=5)
    assert [h.id for h in hits] == [_uid(7)]


# --- N4: the destination shape must follow the data, not the source's meta ----


def test_turso_sparse_lane_to_qdrant_keeps_dense(ms, monkeypatch, qdrant, tmp_path):
    pytest.importorskip("libsql_experimental")
    from shared.impls.turso_vector import TursoVectorStore
    from shared.store_models import PointStruct

    src = TursoVectorStore(url="file::memory:")
    src.ensure_collection("code", dense_dim=DIM, sparse=True)   # ragmcp hybrid mode
    src.upsert("code", [PointStruct(id=_uid(i), vector=[0.1 * i, 0.2, 0.3, 0.4],
                                    payload={"codeChunk": f"def f{i}(): ..."})
                         for i in range(1, 4)])
    out = tmp_path / "turso.jsonl"

    _use(monkeypatch, ms, vec=src)
    _export(ms, out, backend="none+turso")
    # the source really does advertise a sparse lane alongside plain dense lists
    assert _meta(out)["has_sparse"] is True
    assert all(isinstance(r["vector"], list) for r in _records(out).values())

    dst = qdrant()
    _use(monkeypatch, ms, vec=dst)
    _import(ms, out, "none+qdrant")          # N4: used to abort on the first batch

    info = dst.get_collection("code")
    assert info.points_count == 3
    assert info.has_sparse is False          # no sparse vector was in the backup
    hits = dst.query_dense("code", [0.1, 0.2, 0.3, 0.4], limit=3)   # unnamed query works
    assert {h.id for h in hits} == {_uid(1), _uid(2), _uid(3)}
