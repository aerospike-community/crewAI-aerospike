"""Record layout, indexes, dimension tracking and chunking against a live server."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import struct
from typing import Any

import numpy as np
import pytest

import crewai.memory.storage.aerospike_storage as aerospike_module
from crewai.memory.storage.aerospike_storage import (
    AerospikeStorage,
    CorruptAerospikeEmbeddingError,
    _estimate_bytes,
    _get_connection,
    _record_to_entry,
    _sdk,
    _to_micros,
    aerospike_storage_factory,
)
from crewai.memory.storage.backend import EmbeddingDimensionMismatchError
from crewai.memory.types import MemoryRecord


Make = Callable[..., MemoryRecord]
Dump = Callable[[], dict[str, dict[str, Any]]]



def test_save_creates_one_record_per_scope(
    storage: AerospikeStorage, make: Make, dump: Dump
) -> None:
    storage.save(
        [
            make("a1", "/a", [1, 0, 0, 0], categories=["x"]),
            make("a2", "/a", [0, 1, 0, 0], categories=["y"]),
            make("a3", "/a", None),
            make("b1", "/b", [0, 0, 1, 0]),
            make("b2", "/b", [0, 0, 0, 1], categories=["x"]),
        ]
    )

    records = dump()

    assert set(records) == {"/a|0", "/b|0"}
    for bins in records.values():
        assert set(bins) == {
            "scope", "chunk", "rev", "anc", "mem", "emb", "cats", "created_at", "bytes",
        }  # fmt: skip
        assert isinstance(bins["rev"], str) and len(bins["rev"]) == 32
    assert len(records["/a|0"]["mem"]) == 3
    assert len(records["/b|0"]["mem"]) == 2
    assert len(records["/a|0"]["emb"]) == 2
    assert records["/a|0"]["anc"] == ["/", "/a"]
    assert sorted(records["/a|0"]["cats"]) == ["x", "y"]
    assert len(records["/a|0"]["created_at"]) == 3
    for bins in records.values():
        for value in bins["emb"].values():
            assert isinstance(value, bytes)
            assert len(value) == 16


def test_save_shared_timestamps_preserves_byte_estimate(
    storage: AerospikeStorage, make: Make, dump: Dump
) -> None:
    created_at = datetime(2024, 1, 1)
    records = [
        make("first", "/a", [1, 0, 0, 0], created_at=created_at),
        make("a longer second memory", "/a", None, created_at=created_at),
    ]
    storage.save(records[:1])
    storage.save(records[1:])

    bins = dump()["/a|0"]

    assert set(bins["mem"]) == {record.id for record in records}
    assert bins["created_at"] == [_to_micros(created_at)] * 2
    assert bins["bytes"] == sum(
        _estimate_bytes(record.id, _record_to_entry(record), len(record.embedding or ()))
        for record in records
    )
    assert storage.count() == 2
    assert storage.delete(older_than=datetime(2024, 1, 2)) == 2
    assert storage.count() == 0


def _index_names(
    aerospike_server: tuple[str, int, str], prefix: str
) -> list[str]:
    host, port, namespace = aerospike_server
    session = _get_connection(host, port).session
    return sorted(
        index["name"]
        for index in session.info().secondary_indexes(namespace)
        if index["set"] == prefix
    )


def test_indexes_exist_once_after_connect(
    storage: AerospikeStorage,
    aerospike_server: tuple[str, int, str],
    prefix: str,
) -> None:
    assert _index_names(aerospike_server, prefix) == sorted(
        f"{prefix}_{suffix}"
        for suffix in ("scope_idx", "cats_idx", "created_idx", "memids_idx")
    )


def test_reconnect_creates_no_index_error(
    storage: AerospikeStorage,
    aerospike_spec: str,
    aerospike_server: tuple[str, int, str],
    prefix: str,
) -> None:
    before = _index_names(aerospike_server, prefix)
    aerospike_module._indexes_ready.clear()

    again = aerospike_storage_factory(aerospike_spec)

    assert again is not None
    assert _index_names(aerospike_server, prefix) == before
    assert len(before) == 4


def test_dimension_mismatch_on_save_and_update(
    storage: AerospikeStorage, make: Make
) -> None:
    first = make("first", "/a", [1, 0, 0, 0])
    storage.save([first])

    with pytest.raises(EmbeddingDimensionMismatchError) as saved:
        storage.save([make("wide", "/a", [1.0] * 8)])
    assert (saved.value.stored_dim, saved.value.new_dim) == (4, 8)
    assert "reset-memories" in str(saved.value)

    with pytest.raises(EmbeddingDimensionMismatchError) as updated:
        storage.update(first.model_copy(update={"embedding": [1.0] * 8}))
    assert (updated.value.stored_dim, updated.value.new_dim) == (4, 8)

    with pytest.raises(EmbeddingDimensionMismatchError):
        storage.save([make("m1", "/a", [1, 0, 0, 0]), make("m2", "/a", [1.0] * 8)])

    storage.save([make("plain", "/a", None)])
    assert storage.count() == 2

    storage.reset()
    storage.save([make("wide", "/a", [1.0] * 8)])
    assert storage.count() == 1


@pytest.mark.parametrize("fmt", [1, None])
def test_open_rejects_incompatible_metadata_without_modifying_it(
    aerospike_server: tuple[str, int, str],
    aerospike_spec: str,
    prefix: str,
    fmt: int | None,
) -> None:
    host, port, namespace = aerospike_server
    sdk, _ = _sdk()
    session = _get_connection(host, port).session
    meta_key = sdk.DataSet.of(namespace, f"{prefix}_meta").id("store")
    bins = {"dim": 4} if fmt is None else {"dim": 4, "fmt": fmt}
    session.put(meta_key, bins)

    with pytest.raises(
        RuntimeError, match=rf"found fmt={fmt}.*fresh set_prefix.*export"
    ):
        aerospike_storage_factory(aerospike_spec)

    assert session.get(meta_key).bins == bins


def test_open_rejects_unembedded_preview_prefix_without_modifying_it(
    aerospike_server: tuple[str, int, str],
    aerospike_spec: str,
    prefix: str,
    make: Make,
    truncate_test_set: Callable[[Any, str, str], None],
) -> None:
    host, port, namespace = aerospike_server
    sdk, _ = _sdk()
    session = _get_connection(host, port).session
    preview = f"{prefix}_preview"
    meta_set = f"{preview}_meta"
    scope_key = sdk.DataSet.of(namespace, preview).id("/a|0")
    meta_key = sdk.DataSet.of(namespace, meta_set).id("store")
    record = make("preview plain memory", "/a", None)
    entry = _record_to_entry(record)
    bins = {
        "scope": "/a",
        "chunk": 0,
        "anc": ["/", "/a"],
        "mem": {record.id: entry},
        "created_at": [entry["ts"]],
        "bytes": _estimate_bytes(record.id, entry, 0),
    }
    for set_name in (preview, meta_set):
        truncate_test_set(session, namespace, set_name)
    try:
        session.put(scope_key, bins)
        before = session.get(scope_key)
        indexes = _index_names(aerospike_server, preview)

        # A neighboring prefix is unaffected, even though the old set exists.
        assert isinstance(aerospike_storage_factory(aerospike_spec), AerospikeStorage)
        with pytest.raises(RuntimeError, match=r"without rev.*fresh set_prefix.*export"):
            aerospike_storage_factory(f"{aerospike_spec}_preview")

        after = session.get(scope_key)
        assert after.bins == before.bins == bins
        assert after.generation == before.generation
        assert _index_names(aerospike_server, preview) == indexes
        with pytest.raises(sdk.RecordNotFoundError):
            session.get(meta_key)
    finally:
        for set_name in (preview, meta_set):
            truncate_test_set(session, namespace, set_name)


def test_open_and_update_unembedded_current_prefix(
    storage: AerospikeStorage, aerospike_spec: str, make: Make, dump: Dump
) -> None:
    record = make("current plain memory", "/a", None)
    storage.save([record])
    assert "rev" in dump()["/a|0"]

    # This scope set can also be another prefix's metadata set.
    session = storage._session
    foreign_key = storage._scope_set.id("store")
    foreign_bins = {"fmt": 2, "dim": 8}
    session.put(foreign_key, foreign_bins)
    before = session.get(foreign_key)

    reopened = aerospike_storage_factory(aerospike_spec)
    assert isinstance(reopened, AerospikeStorage)
    assert reopened._stored_dim() is None
    record = record.model_copy(update={"content": "updated plain memory"})
    reopened.update(record)
    assert reopened.get_record(record.id) == record
    assert reopened._stored_dim(refresh=True) is None

    embedded = record.model_copy(update={"embedding": [1.0, 0.0, 0.0, 0.0]})
    reopened.update(embedded)
    assert reopened.get_record(record.id) == embedded
    assert reopened.count() == 1
    after = session.get(foreign_key)
    assert after.bins == foreign_bins
    assert after.generation == before.generation


def test_update_rejects_chunk_that_lost_rev_after_open(
    storage: AerospikeStorage, make: Make, dump: Dump
) -> None:
    record = make("current plain memory", "/a", None)
    storage.save([record])
    storage._session.update(storage._key("/a", 0)).bin("rev").remove().execute().close()
    before = dump()

    with pytest.raises(RuntimeError, match=r"without rev.*fresh set_prefix"):
        storage.update(record.model_copy(update={"content": "changed"}))

    assert dump() == before


@pytest.mark.parametrize("dim", [None, 0, -1, 65_537, True, "4", 4.5])
def test_open_rejects_invalid_dimension_in_current_metadata(
    aerospike_server: tuple[str, int, str],
    aerospike_spec: str,
    prefix: str,
    dim: int | str | float | None,
) -> None:
    host, port, namespace = aerospike_server
    sdk, _ = _sdk()
    session = _get_connection(host, port).session
    meta_key = sdk.DataSet.of(namespace, f"{prefix}_meta").id("store")
    bins: dict[str, Any] = {"fmt": 2}
    if dim is not None:
        bins["dim"] = dim
    session.put(meta_key, bins)

    with pytest.raises(RuntimeError, match="Invalid Aerospike memory metadata") as exc:
        aerospike_storage_factory(aerospike_spec)

    assert prefix in str(exc.value)
    assert f"found dim={dim!r}" in str(exc.value)
    assert session.get(meta_key).bins == bins


def test_save_rechecks_store_format_after_open(
    storage: AerospikeStorage,
    aerospike_server: tuple[str, int, str],
    prefix: str,
    make: Make,
    dump: Dump,
) -> None:
    storage.save([make("first", "/a", [1, 0, 0, 0])])
    before = dump()
    host, port, namespace = aerospike_server
    sdk, _ = _sdk()
    session = _get_connection(host, port).session
    # Simulate preview metadata appearing after this client cached the dimension.
    meta_key = sdk.DataSet.of(namespace, f"{prefix}_meta").id("store")
    session.put(meta_key, {"dim": 4, "fmt": 1})

    with pytest.raises(RuntimeError, match=r"found fmt=1.*fresh set_prefix"):
        storage.save([make("second", "/a", [0, 1, 0, 0])])

    assert dump() == before


def test_save_restores_metadata_after_external_reset_at_same_dimension(
    storage: AerospikeStorage, aerospike_spec: str, make: Make
) -> None:
    vector = [1.0, 0.0, 0.0, 0.0]
    storage.save([make("old", "/a", vector)])
    other = aerospike_storage_factory(aerospike_spec)
    assert other is not None
    other.reset()

    replacement = make("new", "/a", vector)
    storage.save([replacement])

    assert [hit.id for hit, _ in other.search(vector)] == [replacement.id]


def test_embedding_blob_is_replaced_and_ranked(
    storage: AerospikeStorage, make: Make, dump: Dump
) -> None:
    initial = [0.1, -0.25, 3.5, 0.0]
    record = make("embedding to replace", "/a", initial)
    other = make("unchanged embedding", "/a", initial)
    storage.save([record, other])
    assert dump()["/a|0"]["emb"][record.id] == struct.pack("<4f", *initial)
    found = storage.get_record(record.id)
    assert found is not None
    assert found.embedding == pytest.approx(initial)

    replaced = [-0.1, 0.25, -3.5, 0.0]
    storage.update(record.model_copy(update={"embedding": replaced}))
    assert dump()["/a|0"]["emb"][record.id] == struct.pack("<4f", *replaced)
    found = storage.get_record(record.id)
    assert found is not None
    assert found.embedding == pytest.approx(replaced)
    hits = storage.search(replaced, scope_prefix="/a", min_score=-1.1)
    assert [hit.id for hit, _ in hits] == [record.id, other.id]
    assert hits[0][0].embedding == pytest.approx(replaced)
    assert [score for _, score in hits] == pytest.approx([1.0, -1.0])


@pytest.mark.parametrize(
    ("blob", "message"),
    [
        (struct.pack("<3f", 1.0, 0.0, 0.0), "expected 4 dimensions, found 3"),
        (struct.pack("<4f", float("nan"), 0.0, 0.0, 0.0), "finite float32"),
    ],
    ids=["wrong-dimension", "nonfinite"],
)
@pytest.mark.parametrize("when", ["before-ranking", "after-ranking"])
def test_corrupt_embedding_is_rejected_on_read_and_search(
    storage: AerospikeStorage,
    make: Make,
    blob: bytes,
    message: str,
    when: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector = [1.0, 0.0, 0.0, 0.0]
    record = make("embedding to corrupt", "/a", vector)
    sibling = make("valid embedding", "/a", vector)
    storage.save([record, sibling])

    def corrupt() -> None:
        (
            storage._session.update(storage._key("/a", 0))
            .bin("emb")
            .map_upsert_items({record.id: blob})
            .execute()
            .close()
        )

    fetch = storage._fetch_entries

    def corrupt_then_fetch(
        requests: list[tuple[Any, list[str]]], with_emb: bool
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        corrupt()
        return fetch(requests, with_emb)

    with monkeypatch.context() as patch:
        if when == "before-ranking":
            corrupt()
        else:
            patch.setattr(storage, "_fetch_entries", corrupt_then_fetch)
        with pytest.raises(CorruptAerospikeEmbeddingError, match=message) as search:
            storage.search(vector, scope_prefix="/a")
        assert record.id in str(search.value)

    with pytest.raises(CorruptAerospikeEmbeddingError, match=message) as read:
        storage.get_record(record.id)
    assert record.id in str(read.value)


def test_readers_refresh_dimension_after_external_reset(
    storage: AerospikeStorage, aerospike_spec: str, make: Make
) -> None:
    storage.save([make("old", "/a", [1.0, 0.0, 0.0, 0.0])])
    stale_searcher = aerospike_storage_factory(aerospike_spec)
    writer = aerospike_storage_factory(aerospike_spec)
    assert stale_searcher is not None and writer is not None
    writer.reset()
    vector = [1.0, 0.0]
    replacement = make("new", "/a", vector)
    writer.save([replacement])

    found = storage.get_record(replacement.id)
    assert found is not None and found.embedding == vector
    # The old query dimension still matches the reader's cache, not the store.
    with pytest.raises(EmbeddingDimensionMismatchError) as caught:
        stale_searcher.search([1.0, 0.0, 0.0, 0.0], scope_prefix="/a")
    assert (caught.value.stored_dim, caught.value.new_dim) == (2, 4)
    assert [hit.id for hit, _ in stale_searcher.search(vector)] == [replacement.id]


@pytest.mark.parametrize("operation", ["get", "search-current-dim", "search-old-dim"])
def test_readers_reject_blob_matching_stale_dimension_after_reset(
    storage: AerospikeStorage, aerospike_spec: str, make: Make, operation: str
) -> None:
    old_vector = [1.0, 0.0, 0.0, 0.0]
    storage.save([make("old", "/a", old_vector)])
    writer = aerospike_storage_factory(aerospike_spec)
    assert writer is not None
    writer.reset()
    vector = [1.0, 0.0]
    record = make("new", "/a", vector)
    writer.save([record])
    (
        writer._session.update(writer._key("/a", 0))
        .bin("emb")
        .map_upsert_items({record.id: struct.pack("<4f", *old_vector)})
        .execute()
        .close()
    )

    if operation == "search-old-dim":
        with pytest.raises(EmbeddingDimensionMismatchError) as caught:
            storage.search(old_vector, scope_prefix="/a")
        assert (caught.value.stored_dim, caught.value.new_dim) == (2, 4)
    else:
        with pytest.raises(
            CorruptAerospikeEmbeddingError, match="expected 2 dimensions, found 4"
        ):
            if operation == "get":
                storage.get_record(record.id)
            else:
                storage.search(vector, scope_prefix="/a")


def test_chunk_rollover_only_near_limit(
    aerospike_spec: str, make: Make, dump: Dump
) -> None:
    limit = 3_000
    storage = AerospikeStorage(
        aerospike_module.parse_aerospike_spec(aerospike_spec), chunk_limit_bytes=limit
    )
    below = [make(f"small {i}", "/s", [1, 0, 0, 0]) for i in range(3)]
    storage.save(below)
    assert set(dump()) == {"/s|0"}
    assert len(dump()["/s|0"]["mem"]) == 3

    saved = list(below)
    first_overflow_bytes = None
    for i in range(40):
        record = make(f"entry {i} " + "x" * 100, "/s", [0, 1, 0, 0])
        storage.save([record])
        saved.append(record)
        records = dump()
        if "/s|1" in records and first_overflow_bytes is None:
            first_overflow_bytes = records["/s|0"]["bytes"]
    records = dump()

    assert "/s|1" in records
    # The next chunk appears only when one more memory would not fit in the first.
    assert first_overflow_bytes is not None
    assert limit - 400 < first_overflow_bytes <= limit
    for bins in records.values():
        assert bins["bytes"] <= limit  # far below the 1 MiB server ceiling
    assert sum(len(b["mem"]) for b in records.values()) == len(saved)
    for record in saved:
        found = storage.get_record(record.id)
        assert found is not None and found.content == record.content


def test_one_save_larger_than_a_chunk_is_split(
    aerospike_spec: str, make: Make, dump: Dump
) -> None:
    limit = 2_000
    storage = AerospikeStorage(
        aerospike_module.parse_aerospike_spec(aerospike_spec), chunk_limit_bytes=limit
    )
    batch = [make(f"entry {i} " + "y" * 200, "/big", [1, 0, 0, 0]) for i in range(30)]

    storage.save(batch)

    records = dump()
    assert len(records) > 1
    assert sum(len(b["mem"]) for b in records.values()) == 30
    for bins in records.values():
        assert bins["bytes"] <= limit
    assert storage.count("/big") == 30


def test_get_record_roundtrip(storage: AerospikeStorage, make: Make) -> None:
    embedding = [0.1, -0.25, 0.5, 0.75]
    record = make(
        "Launch review on Friday",
        "/proj/a",
        embedding,
        categories=["planning", "q3"],
        metadata={"owner": "sam", "nested": {"a": [1, 2, {"b": None}]}, "flag": True},
        importance=0.8,
        source="user-1",
        private=True,
        created_at=datetime(2024, 5, 6, 7, 8, 9, 123456),
        last_accessed=datetime(2024, 5, 7, 8, 9, 10, 654321),
    )
    storage.save([record])

    found = storage.get_record(record.id)

    assert found is not None
    assert found.content == record.content
    assert found.scope == "/proj/a"
    assert found.categories == ["planning", "q3"]
    assert found.metadata == record.metadata
    assert found.importance == 0.8
    assert found.source == "user-1"
    assert found.private is True
    assert found.created_at == datetime(2024, 5, 6, 7, 8, 9, 123456)
    assert found.last_accessed == datetime(2024, 5, 7, 8, 9, 10, 654321)
    assert found.embedding is not None
    np.testing.assert_allclose(found.embedding, embedding, atol=1e-6)
    assert storage.get_record("no-such-id") is None


def test_update_replaces_moves_and_inserts(
    storage: AerospikeStorage, make: Make, dump: Dump
) -> None:
    stay = make("keep me", "/a", [1, 0, 0, 0])
    move = make("move me", "/b", [0, 1, 0, 0], metadata={"v": 1})
    storage.save([stay, move])

    storage.update(stay.model_copy(update={"content": "changed", "metadata": {"v": 2}}))
    found = storage.get_record(stay.id)
    assert found is not None
    assert (found.content, found.metadata) == ("changed", {"v": 2})
    assert storage.count() == 2

    storage.update(move.model_copy(update={"scope": "/c"}))
    moved = storage.get_record(move.id)
    assert moved is not None and moved.scope == "/c"
    assert set(dump()) == {"/a|0", "/c|0"}  # the emptied old record is gone
    assert storage.count() == 2

    fresh = make("brand new", "/d", [0, 0, 1, 0])
    storage.update(fresh)
    inserted = storage.get_record(fresh.id)
    assert inserted is not None and inserted.scope == "/d"
    assert storage.count() == 3


@pytest.mark.parametrize(
    ("after_read", "leave_chunk"),
    [(False, True), (True, True), (True, False)],
    ids=["before-read", "after-read", "whole-chunk-after-read"],
)
def test_update_after_concurrent_entry_delete_is_findable_by_age(
    storage: AerospikeStorage,
    aerospike_spec: str,
    make: Make,
    dump: Dump,
    monkeypatch: pytest.MonkeyPatch,
    after_read: bool,
    leave_chunk: bool,
) -> None:
    deleter = aerospike_storage_factory(aerospike_spec)
    assert deleter is not None
    target = make("target", "/a", [1, 0, 0, 0], created_at=datetime(2024, 1, 1))
    survivor = make("survivor", "/a", [1, 0, 0, 0], created_at=datetime(2024, 1, 3))
    storage.save([target, survivor] if leave_chunk else [target])
    assert len(dump()) == 1
    replacement = target.model_copy(update={"content": "updated target"})
    key = storage._key("/a", 0)
    bytes_after_delete = 0
    deleted = False

    def delete_target() -> None:
        nonlocal deleted, bytes_after_delete
        assert deleter.delete(record_ids=[target.id]) == 1
        deleted = True
        (row,) = deleter._read_bins([key], ["bytes"])
        assert (row is not None) == leave_chunk
        if row is not None:
            bytes_after_delete = row[0]["bytes"]

    locate = storage._locate
    read = storage._read_entries

    def locate_then_delete(record_ids: list[str]) -> dict[str, list[tuple[str, int]]]:
        locations = locate(record_ids)
        delete_target()
        return locations

    def read_then_delete(
        requests: list[tuple[Any, list[str]]], with_emb: bool, *, with_rev: bool = False
    ) -> list[tuple[dict[str, Any], int] | None]:
        rows = read(requests, with_emb, with_rev=with_rev)
        if not deleted:
            assert rows[0] is not None and target.id in rows[0][0]["mem"]
            delete_target()
        return rows

    with monkeypatch.context() as patch:
        if after_read:
            patch.setattr(storage, "_read_entries", read_then_delete)
        else:
            patch.setattr(storage, "_locate", locate_then_delete)
        storage.update(replacement)

    assert deleted
    found = storage.get_record(target.id)
    assert found is not None
    assert (found.content, found.embedding) == (
        replacement.content,
        replacement.embedding,
    )
    assert dump()["/a|0"]["bytes"] == bytes_after_delete + _estimate_bytes(
        replacement.id, _record_to_entry(replacement), len(replacement.embedding or ())
    )
    assert storage.delete(older_than=datetime(2024, 1, 2)) == 1
    assert storage.get_record(target.id) is None
    assert (storage.get_record(survivor.id) is not None) == leave_chunk


@pytest.mark.parametrize(
    "created_at", [datetime(2024, 1, 1), datetime(2024, 1, 2)], ids=["same-ts", "new-ts"]
)
def test_update_retries_after_chunk_recreated_with_same_generation(
    storage: AerospikeStorage,
    aerospike_spec: str,
    make: Make,
    dump: Dump,
    monkeypatch: pytest.MonkeyPatch,
    created_at: datetime,
) -> None:
    other = aerospike_storage_factory(aerospike_spec)
    assert other is not None
    target = make("target", "/a", [1, 0, 0, 0], created_at=datetime(2024, 1, 1))
    survivor = make("survivor", "/a", [0, 1, 0, 0], created_at=datetime(2024, 1, 4))
    storage.save([target])
    replacement = target.model_copy(
        update={"content": "updated target", "created_at": created_at}
    )
    key = storage._key("/a", 0)
    read = storage._read_entries
    recreated = False

    def read_then_recreate(
        requests: list[tuple[Any, list[str]]], with_emb: bool, *, with_rev: bool = False
    ) -> list[tuple[dict[str, Any], int] | None]:
        nonlocal recreated
        rows = read(requests, with_emb, with_rev=with_rev)
        if not recreated:
            stale = rows[0]
            assert stale is not None and target.id in stale[0]["mem"]
            assert other.delete(record_ids=[target.id]) == 1
            assert other._read_bins([key], ["mem"]) == [None]
            other.save([survivor])
            (current,) = other._read_bins([key], ["mem"])
            assert current is not None and set(current[0]["mem"]) == {survivor.id}
            assert current[1] == stale[1] == 1
            recreated = True
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_read_entries", read_then_recreate)
        storage.update(replacement)

    assert recreated
    found = storage.get_record(target.id)
    assert found is not None and found.content == replacement.content
    bins = dump()["/a|0"]
    assert sorted(bins["created_at"]) == [
        _to_micros(replacement.created_at),
        _to_micros(survivor.created_at),
    ]
    assert bins["bytes"] == sum(
        _estimate_bytes(record.id, _record_to_entry(record), len(record.embedding or ()))
        for record in (replacement, survivor)
    )
    assert storage.delete(older_than=datetime(2024, 1, 3)) == 1
    assert storage.get_record(target.id) is None
    assert storage.get_record(survivor.id) is not None


@pytest.mark.parametrize("whole_chunk", [True, False], ids=["whole", "partial"])
def test_delete_retries_after_chunk_recreated_with_same_generation(
    storage: AerospikeStorage,
    aerospike_spec: str,
    make: Make,
    dump: Dump,
    monkeypatch: pytest.MonkeyPatch,
    whole_chunk: bool,
) -> None:
    other = aerospike_storage_factory(aerospike_spec)
    assert other is not None
    vector = [1, 0, 0, 0]
    created_at = datetime(2024, 1, 1)
    target = make("target", "/a", vector, created_at=created_at)
    remaining = make("remaining", "/a", vector)
    replacement = make("replacement", "/a", vector, created_at=created_at)
    storage.save([target] if whole_chunk else [target, remaining])
    read = storage._read_bins
    new_bins: dict[str, Any] = {}

    def read_then_recreate(
        keys: list[Any], bins: list[str]
    ) -> list[tuple[dict[str, Any], int] | None]:
        rows = read(keys, bins)
        if "mem" in bins and not new_bins:
            assert rows[0] is not None and target.id in rows[0][0]["mem"]
            assert other.delete(scope_prefix="/a") == (1 if whole_chunk else 2)
            other.save([replacement])
            (current,) = other._read_bins(keys, bins)
            assert current is not None and current[1] == rows[0][1] == 1
            new_bins.update(dump()["/a|0"])
        return rows

    monkeypatch.setattr(storage, "_read_bins", read_then_recreate)

    assert storage.delete(record_ids=[target.id]) == 0
    assert new_bins
    assert dump()["/a|0"] == new_bins


def test_update_without_embedding_drops_the_old_vector(
    storage: AerospikeStorage, make: Make, dump: Dump
) -> None:
    record = make("vector first", "/a", [1, 0, 0, 0])
    storage.save([record])

    storage.update(record.model_copy(update={"embedding": None}))

    assert dump()["/a|0"].get("emb", {}) == {}
    assert storage.search([1, 0, 0, 0]) == []


def test_hostile_strings_roundtrip(storage: AerospikeStorage, make: Make) -> None:
    quote_scope = "/a\"b'c/d;e\\f/ünï/ключ"
    long_text = "q" * 500
    hostile = make(
        "quotes ' \" ; \\ ☃",
        quote_scope,
        [1, 0, 0, 0],
        record_id="id'\"; DROP \\ ü " + "i" * 400,
        categories=["it's", 'say "hi"', "semi;colon", "back\\slash", long_text],
        metadata={"k'ey": "v\"al;\\", "long": long_text, "uni": "é中"},
    )
    bystander = make("bystander", "/a", [0, 1, 0, 0], categories=["it's"])
    storage.save([hostile, bystander])

    found = storage.get_record(hostile.id)
    assert found is not None
    assert (found.id, found.scope, found.categories) == (
        hostile.id,
        quote_scope,
        hostile.categories,
    )
    assert found.metadata == hostile.metadata

    only_hostile = storage.search([1, 0, 0, 0], scope_prefix=quote_scope, min_score=-1)
    assert [r.id for r, _ in only_hostile] == [hostile.id]
    by_category = storage.search([1, 0, 0, 0], categories=['say "hi"'], min_score=-1)
    assert [r.id for r, _ in by_category] == [hostile.id]
    by_long = storage.search([1, 0, 0, 0], categories=[long_text], min_score=-1)
    assert [r.id for r, _ in by_long] == [hostile.id]

    # A prefix or id shaped like an injection matches nothing and breaks nothing.
    assert storage.search([1, 0, 0, 0], scope_prefix="/a' OR '1'='1", min_score=-1) == []
    assert storage.get_record("x' OR '1'='1") is None
    assert storage.delete(record_ids=["x' OR '1'='1"]) == 0
    assert storage.count() == 2

    assert storage.delete(record_ids=[hostile.id]) == 1
    assert storage.count() == 1
    assert storage.get_record(bystander.id) is not None
