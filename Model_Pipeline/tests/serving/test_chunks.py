import gzip
from datetime import datetime, timezone

import numpy as np
import pytest

from serving.chunks import HEADER, MAGIC, BadChunk, ChunkStore, encode_chunk, hour_of, read_chunk

HOUR = datetime(2026, 11, 28, 10, tzinfo=timezone.utc)
HOUR_MS = int(HOUR.timestamp() * 1000)


def chunk(start_ms, seconds=600, rate=100, cpg=1000, seed=0):
    rng = np.random.default_rng(seed)
    return encode_chunk(start_ms, rate, cpg, rng.integers(-2000, 2000, size=(seconds * rate, 3)))


def test_a_chunk_reads_back_as_written():
    counts = np.arange(30, dtype=np.int16).reshape(10, 3)
    header, xyz = read_chunk(encode_chunk(HOUR_MS, 100, 1000, counts))
    assert header == {"start_ms": HOUR_MS, "rate_hz": 100, "counts_per_g": 1000, "samples": 10}
    np.testing.assert_array_equal(xyz, counts)


@pytest.mark.parametrize("data, match", [
    (b"not gzip at all", "not gzip"),
    (gzip.compress(b"tiny"), "short"),
    (gzip.compress(HEADER.pack(b"XXXX", 0, 100, 1000, 0)), "not a CLA1"),
    (gzip.compress(HEADER.pack(MAGIC, 0, 100, 1000, 5) + b"\0" * 6), "wrong length"),
])
def test_a_broken_chunk_is_refused(data, match):
    with pytest.raises(BadChunk, match=match):
        read_chunk(data)


def test_the_store_lists_every_chunk_with_samples_in_an_hour(tmp_path):
    store = ChunkStore(str(tmp_path / "chunks"))
    before = store.put("p1", chunk(HOUR_MS - 300_000), worn_minutes=10)        # 09:55-10:05, crosses in
    data = chunk(HOUR_MS + 600_000)                 # kept: gzip stamps the time, so packing again differs
    inside = store.put("p1", data, worn_minutes=3)
    store.put("p1", chunk(HOUR_MS - 1_200_000), worn_minutes=10)              # 09:40-09:50, ends before
    store.put("p1", chunk(HOUR_MS + 3_600_000), worn_minutes=10)              # the next hour
    store.put("p2", chunk(HOUR_MS), worn_minutes=10)                          # someone else
    (tmp_path / "chunks" / "p1" / "20261128T10" / "notes.txt").write_text("not a chunk")
    refs = store.hour("p1", HOUR)
    assert [r.name for r in refs] == [before.name, inside.name]
    got = refs[1]
    assert (got.start_ms, got.rate_hz, got.samples, got.worn_minutes) == (HOUR_MS + 600_000, 100, 60_000, 3)
    assert got.end_ms == HOUR_MS + 1_200_000 and got.minutes == 10
    assert store.read(got) == data
    assert hour_of(HOUR_MS + 599_000) == HOUR


def test_a_resent_chunk_is_the_same_one_and_a_patient_can_be_deleted(tmp_path):
    store = ChunkStore(str(tmp_path / "chunks"))
    store.put("p1", chunk(HOUR_MS), worn_minutes=10)
    store.put("p1", chunk(HOUR_MS), worn_minutes=10)
    assert len(store.hour("p1", HOUR)) == 1
    store.delete_patient("p1")
    assert store.hour("p1", HOUR) == []
    store.delete_patient("nobody")                    # nothing there: nothing fails
    with pytest.raises(BadChunk):
        store.put("p1", b"junk", worn_minutes=1)
