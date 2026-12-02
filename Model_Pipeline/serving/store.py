"""What the engine keeps of each patient-hour, so an hour is cut and featurised once, not every call.

One record per patient-hour (a folder or gs://, written whole, so two writers can't leave half a
record):

    time_s, worn, mean   each window's start in the hour, wear and per-axis mean: all the
                         orientation decision reads of the hour, so it can look back days cheaply
    chunks               the chunks the hour was cut from; a new or late one means cutting it again
    final                the hour had ended (plus the grace period) when it was cut
    turned, side         the orientation its sums were computed with
    count, s1, s2        its worn windows' feature sums (patient_baseline.HourSums): what the
                         patient baseline keeps of a past hour; absent for a model without one

Records are kept per key: harnet10's weights, the window spec and the data pipeline's config. A
release with other features or another cut starts a new key (and refills it from the chunks)
instead of mixing the two. Deleting a patient deletes their records under every key.

    <root>/<key>/<patient>/<YYYYMMDDTHH>.npz
"""

import io
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Tuple

import numpy as np
from fsspec.implementations.local import LocalFileSystem

from model_pipeline.steps import register

HOUR_FILE = "%Y%m%dT%H"


@dataclass(frozen=True, eq=False)
class HourRecord:
    hour: datetime
    time_s: np.ndarray                 # (n,) int64 seconds into the hour
    worn: np.ndarray                   # (n,) bool
    mean: np.ndarray                   # (n, 3) float64
    chunks: Tuple[str, ...]
    final: bool
    turned: Optional[np.ndarray] = None    # (n,) bool, the orientation the sums used
    side: Optional[str] = None
    count: Optional[float] = None          # worn windows summed
    s1: Optional[np.ndarray] = None        # (features,) float64
    s2: Optional[np.ndarray] = None

    @property
    def has_sums(self) -> bool:
        return self.s1 is not None

    def sums_valid_for(self, turned: np.ndarray, side: str) -> bool:
        """Its sums were computed with this orientation (a bout's decision can change as it grows)."""
        return self.has_sums and self.side == side and self.turned is not None and \
            np.array_equal(self.turned, np.asarray(turned, dtype=bool))


def store_key(harnet10: Optional[str], spec_version: int, config: str) -> str:
    """The key records are kept under: what the features and windows depend on."""
    return f"h{(harnet10 or 'none')[:12]}-w{spec_version}-c{config}"


class HourStore:
    """The records under one key. Final records don't change, so the most recent are also kept in memory:
    scoring every minute reads up to a week of past hours, which shouldn't mean a week of reads each time."""

    def __init__(self, root: str, key: str, memory_records: int = 20_000):
        self.root, self.key = str(root).rstrip("/"), key
        self._memory: "OrderedDict[Tuple[str, datetime], HourRecord]" = OrderedDict()
        self._memory_records = memory_records
        self._lock = threading.Lock()

    def _path(self, patient: str, hour: datetime) -> str:
        name = hour.astimezone(timezone.utc).strftime(HOUR_FILE) + ".npz"
        return register._join(self.root, self.key, patient, name)

    def _remember(self, patient: str, record: HourRecord) -> None:
        if not record.final:
            return
        with self._lock:
            self._memory[(patient, record.hour)] = record
            self._memory.move_to_end((patient, record.hour))
            while len(self._memory) > self._memory_records:
                self._memory.popitem(last=False)

    def get(self, patient: str, hour: datetime) -> Optional[HourRecord]:
        with self._lock:
            remembered = self._memory.get((patient, hour))
            if remembered is not None:
                self._memory.move_to_end((patient, hour))
                return remembered
        record = self._read(patient, hour)
        if record is not None:
            self._remember(patient, record)
        return record

    def _read(self, patient: str, hour: datetime) -> Optional[HourRecord]:
        fs, inner = register._fs(self._path(patient, hour))
        try:
            with fs.open(inner, "rb") as f:
                data = np.load(io.BytesIO(f.read()), allow_pickle=False)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):             # a damaged record is cut again, never a failed call
            return None
        sums = "s1" in data.files
        return HourRecord(hour=hour, time_s=data["time_s"].astype(np.int64), worn=data["worn"].astype(bool),
                          mean=data["mean"].astype(np.float64), chunks=tuple(str(c) for c in data["chunks"]),
                          final=bool(data["final"]),
                          turned=data["turned"].astype(bool) if "turned" in data.files else None,
                          side=str(data["side"]) if "side" in data.files else None,
                          count=float(data["count"]) if sums else None,
                          s1=data["s1"] if sums else None, s2=data["s2"] if sums else None)

    def put(self, patient: str, record: HourRecord) -> None:
        arrays = {"time_s": record.time_s.astype(np.int64), "worn": record.worn.astype(bool),
                  "mean": record.mean.astype(np.float64), "chunks": np.array(record.chunks, dtype=str),
                  "final": np.array(record.final)}
        if record.turned is not None:
            arrays["turned"] = record.turned.astype(bool)
            arrays["side"] = np.array(record.side or "", dtype=str)
        if record.has_sums:
            arrays.update(count=np.array(record.count), s1=record.s1.astype(np.float64),
                          s2=record.s2.astype(np.float64))
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        fs, inner = register._fs(self._path(patient, record.hour))
        # Only a folder needs its parents made. GCS has no folders, and gcsfs's makedirs looks up the
        # whole bucket, which the engine may not: it's granted engine-store/ only (infra/engine.tf).
        if isinstance(fs, LocalFileSystem):
            fs.makedirs(inner.rsplit("/", 1)[0], exist_ok=True)
        with fs.open(inner, "wb") as f:
            f.write(buffer.getvalue())
        self._remember(patient, record)

    def delete_patient(self, patient: str) -> None:
        """The patient's records under every key (at the end of monitoring)."""
        with self._lock:
            for key in [k for k in self._memory if k[0] == patient]:
                del self._memory[key]
        fs, root = register._fs(self.root)
        if not fs.isdir(root):
            return
        for key_dir in fs.ls(root, detail=False):
            target = key_dir.rstrip("/") + "/" + patient
            if fs.exists(target):
                fs.rm(target, recursive=True)
