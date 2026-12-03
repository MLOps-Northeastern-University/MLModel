"""The watch's chunks: their format, and where they're kept for the engine (a folder or gs://).

The format is the app's (AndroidApp core/watch/AccelChunk.java): gzip of a little-endian header
(magic CLA1, start_ms, rate, counts per g, samples), then x, y, z for each sample as int16 counts.
The codec is the Backend's (app/watch.py), moved here so the Backend and the engine read chunks
with one copy of it.

The Backend writes each chunk it accepts to the chunk store, exactly as the phone sent it; the
engine only reads. A chunk is named by what makes it unique and what the engine needs before
opening it, so listing an hour tells it everything:

    <root>/<patient>/<YYYYMMDDTHH>/<start_ms>-<rate_hz>-<samples>-w<worn_minutes>.cla1

The hour folder is the hour the chunk starts in. A chunk lasts at most an hour (MAX_SAMPLES at
the lowest rate the app uses), so an hour's chunks are in its own folder and the one before.
Deleting a patient's data deletes <root>/<patient>/.
"""

import gzip
import re
import struct
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List

import numpy as np
from fsspec.implementations.local import LocalFileSystem

from model_pipeline.steps import register

MAGIC = b"CLA1"
HEADER = struct.Struct("<4sqhhi")  # magic, start_ms, rate, counts_per_g, samples
MAX_SAMPLES = 200 * 3600  # an hour at 200 Hz, as the app allows
COUNTS = np.dtype("<i2")
HOUR_FOLDER = "%Y%m%dT%H"
NAME = re.compile(r"^(?P<start_ms>\d+)-(?P<rate>\d+)-(?P<samples>\d+)-w(?P<worn>\d+)\.cla1$")


class BadChunk(ValueError):
    """Anything that isn't a well-formed CLA1 chunk: not gzip, too big, the wrong magic, or a
    body that doesn't match its header."""


def gunzip_limited(data: bytes, limit: int) -> bytes:
    """Unpack gzip, refusing anything that unpacks to more than limit bytes (a gzip bomb)."""
    unpacker = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    try:
        raw = unpacker.decompress(data, limit + 1)
    except zlib.error as error:
        raise BadChunk("not gzip") from error
    if len(raw) > limit:
        raise BadChunk("too large")
    return raw


def read_chunk(data: bytes):
    """A chunk's header {"start_ms", "rate_hz", "counts_per_g", "samples"}, and its (n, 3) int16 counts."""
    raw = gunzip_limited(data, HEADER.size + MAX_SAMPLES * 6)
    if len(raw) < HEADER.size:
        raise BadChunk("short chunk")
    magic, start_ms, rate, counts_per_g, n = HEADER.unpack_from(raw)
    if magic != MAGIC or n < 0 or n > MAX_SAMPLES or rate <= 0 or counts_per_g <= 0:
        raise BadChunk("not a CLA1 chunk")
    if len(raw) != HEADER.size + n * 6:
        raise BadChunk("wrong length")
    xyz = np.frombuffer(raw, dtype=COUNTS, offset=HEADER.size).reshape(n, 3)
    return {"start_ms": start_ms, "rate_hz": rate, "counts_per_g": counts_per_g, "samples": n}, xyz


def encode_chunk(start_ms: int, rate_hz: int, counts_per_g: int, xyz) -> bytes:
    """Pack samples ((n, 3) counts, or x, y, z, x, ...) the way the app does. For tests and tools."""
    body = np.asarray(xyz, dtype=COUNTS).reshape(-1)
    return gzip.compress(HEADER.pack(MAGIC, start_ms, rate_hz, counts_per_g, len(body) // 3) + body.tobytes())


@dataclass(frozen=True)
class ChunkRef:
    """A stored chunk, known from its name alone."""

    path: str
    start_ms: int
    rate_hz: int
    samples: int
    worn_minutes: int

    @property
    def end_ms(self) -> int:
        return self.start_ms + (self.samples * 1000) // self.rate_hz

    @property
    def minutes(self) -> float:
        return self.samples / self.rate_hz / 60

    @property
    def name(self) -> str:
        return self.path.rstrip("/").rsplit("/", 1)[-1]


def hour_of(start_ms: int) -> datetime:
    """The UTC hour a moment falls in."""
    return datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)


class ChunkStore:
    """The chunks under one root: a folder or a gs:// prefix."""

    def __init__(self, root: str):
        self.root = str(root).rstrip("/")

    def _folder(self, patient: str, hour: datetime) -> str:
        return register._join(self.root, patient, hour.astimezone(timezone.utc).strftime(HOUR_FOLDER))

    def put(self, patient: str, data: bytes, worn_minutes: int) -> ChunkRef:
        """Keep a chunk (as the Backend does on upload). A resend is the same name, so it's harmless."""
        header, _ = read_chunk(data)
        name = f"{header['start_ms']}-{header['rate_hz']}-{header['samples']}-w{int(worn_minutes)}.cla1"
        path = register._join(self._folder(patient, hour_of(header["start_ms"])), name)
        fs, inner = register._fs(path)
        # Only a folder needs its parents made. GCS has no folders, and gcsfs's makedirs looks up the
        # whole bucket, which deploy.py's smoke test may not: it's granted chunks/deploy-smoke only
        # (infra/deploy_access.tf). As in store.py's HourStore.put.
        if isinstance(fs, LocalFileSystem):
            fs.makedirs(inner.rsplit("/", 1)[0], exist_ok=True)
        with fs.open(inner, "wb") as f:
            f.write(data)
        return ChunkRef(path, header["start_ms"], header["rate_hz"], header["samples"], int(worn_minutes))

    def hour(self, patient: str, hour: datetime) -> List[ChunkRef]:
        """The patient's chunks with any samples in this hour, oldest first."""
        start_ms = int(hour.timestamp() * 1000)
        end_ms = start_ms + 3600 * 1000
        refs = []
        for folder in (self._folder(patient, hour - timedelta(hours=1)), self._folder(patient, hour)):
            fs, inner = register._fs(folder)
            fs.invalidate_cache(inner)           # gcsfs keeps listings; a new chunk must show up
            if not fs.isdir(inner):
                continue
            for listed in fs.ls(inner, detail=False):
                name = listed.rstrip("/").rsplit("/", 1)[-1]
                match = NAME.match(name)
                if not match:
                    continue
                # Rebuilt from the folder: gcsfs lists paths without their gs:// prefix.
                ref = ChunkRef(register._join(folder, name), int(match["start_ms"]), int(match["rate"]),
                               int(match["samples"]), int(match["worn"]))
                if ref.start_ms < end_ms and ref.end_ms > start_ms and ref.samples:
                    refs.append(ref)
        return sorted(refs, key=lambda r: r.start_ms)

    def read(self, ref: ChunkRef) -> bytes:
        fs, inner = register._fs(ref.path)
        with fs.open(inner, "rb") as f:
            return f.read()

    def delete_patient(self, patient: str) -> None:
        """Every chunk of the patient (at the end of monitoring)."""
        fs, inner = register._fs(register._join(self.root, patient))
        if fs.exists(inner):
            fs.rm(inner, recursive=True)
