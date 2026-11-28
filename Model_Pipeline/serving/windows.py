"""A patient's 10-s windows from their watch chunks, cut and oriented the way the data pipeline does.

The same steps, in the same order, as the Backend's scoring did (Backend app/scoring/inputs.py),
with the data pipeline's own code (data_pipeline.sensor) and config, so live windows match the
ones the model trained on:

    1. cut_hour: one hour's samples (from every chunk with samples in it) into windows, resampled
       to 30 Hz on the hour's grid, each axis's mean kept for the orientation check, then removed.
       Each window takes the watch's wear signal of the chunk its middle falls in (worn when the
       watch counted at least half the chunk worn): there's no temperature, so the sensor's own
       test never marks a window off, and the watch's signal does.
    2. turned_by_window: whether the watch was strapped on turned round, decided per wear bout
       across hours (a bout ends when the watch is off 30 minutes), on all its worn windows (there's
       no diary to say which were waking, as training had).
    3. orient: flip the axes of a turned watch back, and mirror a left wrist, so every wrist reads
       alike.

An hour's windows depend only on its own samples, so each hour is cut once and kept (serving/
store.py); only the orientation looks across hours, and it needs just each window's time, wear and
mean, which are kept with the hour.
"""

import copy
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from model_pipeline.core.data import Windows
from serving.chunks import ChunkRef, read_chunk

HOUR_S = 3600
# A chunk counts as worn when the watch said it was worn for at least half of it.
WORN_SHARE = 0.5
# The data pipeline's config sections the windows depend on; a change to any is a new store key.
SECTIONS = ("sensor", "windows", "wear", "orientation")
DATA_PIPELINE = Path(os.environ.get("DATA_PIPELINE_DIR") or Path(__file__).resolve().parents[2] / "Data_Pipeline")


def sensor():
    """The data pipeline's sensor module, from its folder next to this one (or DATA_PIPELINE_DIR)."""
    if str(DATA_PIPELINE) not in sys.path:
        sys.path.insert(0, str(DATA_PIPELINE))
    from data_pipeline import sensor as module
    return module


@lru_cache
def data_config(path: str = "") -> dict:
    """The sections of the data pipeline's config (config/pipeline.yaml) that cut and orient windows."""
    with open(path or DATA_PIPELINE / "config" / "pipeline.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {name: cfg[name] for name in SECTIONS}


def config_key(cfg: dict) -> str:
    """A short fingerprint of those sections: windows cut under another config are never mixed in."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True, eq=False)
class HourWindows:
    """One hour's windows, before orientation."""

    hour: datetime               # its start, UTC
    time_s: np.ndarray           # (n,) int64 each window's start, seconds into the hour
    worn: np.ndarray             # (n,) bool, as sensor.wear_flags gives it
    mean: np.ndarray             # (n, 3) float64 each axis's mean before it was removed (orientation)
    signal: np.ndarray           # (n, 3, samples) float32, the mean removed, not oriented
    chunks: Tuple[str, ...]      # the chunks it was cut from, by name: new or late ones mean cutting again

    def __len__(self):
        return len(self.time_s)


def _chunk_worn(ref: ChunkRef) -> bool:
    return ref.minutes > 0 and ref.worn_minutes >= WORN_SHARE * ref.minutes


def cut_hour(hour: datetime, chunks: Sequence[Tuple[ChunkRef, bytes]], cfg: dict) -> HourWindows:
    """Cut one hour into windows, from every chunk with samples in it (ChunkStore.hour, then read)."""
    s = sensor()
    origin = hour.timestamp()
    pieces = []
    for ref, data in sorted(chunks, key=lambda c: c[0].start_ms):
        header, counts = read_chunk(data)
        rate = header["rate_hz"]
        t = header["start_ms"] / 1000 - origin + np.arange(len(counts)) / rate
        inside = (t >= 0) & (t < HOUR_S)
        if inside.any():
            pieces.append((t[inside], counts[inside].astype(float) / header["counts_per_g"], rate, ref))
    names = tuple(ref.name for ref, _ in sorted(chunks, key=lambda c: c[0].start_ms))
    if pieces:
        # One recording's samples in the hour, at one rate (a recording's chunks share it).
        rate = pieces[0][2]
        pieces = [p for p in pieces if p[2] == rate]
        t = np.concatenate([p[0] for p in pieces])
        xyz = np.concatenate([p[1] for p in pieces])
        samples = pd.DataFrame({"Time": t, "X": xyz[:, 0], "Y": xyz[:, 1], "Z": xyz[:, 2]})
        hour_cfg = copy.deepcopy(cfg)
        hour_cfg["sensor"]["sampling_rate_hz"] = rate
        win = s.hour_windows(samples, 0, hour_cfg)
    else:
        win = s.empty_windows(cfg)
    time_s = np.asarray(win["time_s"], dtype=np.int64)
    middle = time_s + cfg["windows"]["seconds"] / 2
    watch_worn = np.zeros(len(time_s), bool)
    for piece_t, _, _, ref in pieces:
        inside = (middle >= piece_t[0]) & (middle <= piece_t[-1])
        watch_worn[inside] = _chunk_worn(ref)
    worn = s.wear_flags(time_s, win["signal"], np.full(len(time_s), np.nan), watch_worn, cfg) if len(time_s) \
        else np.zeros(0, bool)
    return HourWindows(hour, time_s, np.asarray(worn, dtype=bool), np.asarray(win["mean"], dtype=np.float64),
                       np.asarray(win["signal"], dtype=np.float32), names)


def turned_by_window(hours: Sequence[Tuple[datetime, np.ndarray, np.ndarray, np.ndarray]],
                     cfg: dict) -> List[np.ndarray]:
    """Whether each window's watch was turned round, decided per wear bout across all these hours.

    Args:
        hours: (hour, time_s, worn, mean) for each hour, oldest first: everything the decision reads.

    Returns:
        One boolean array per hour, matching its windows.
    """
    s = sensor()
    if not hours:
        return []
    origin = hours[0][0]
    time = np.concatenate([(h - origin).total_seconds() + t for h, t, _, _ in hours]) if hours else np.zeros(0)
    worn = np.concatenate([w for _, _, w, _ in hours]).astype(bool)
    mean = np.concatenate([m.reshape(-1, 3) for _, _, _, m in hours])
    if not len(time):
        return [np.zeros(0, bool) for _ in hours]
    bouts = s.wear_bouts(time, worn, cfg["orientation"]["rewear_gap_minutes"] * 60)
    turned = s.turned_by_bout(mean, worn, worn, bouts, cfg)
    return np.split(turned, np.cumsum([len(t) for _, t, _, _ in hours])[:-1])


def orient(signal: np.ndarray, turned: np.ndarray, side: str, cfg: dict) -> np.ndarray:
    """A copy of the signal read as a left wrist worn the usual way (sensor.orient)."""
    out = np.array(signal, dtype=np.float32, copy=True)
    if len(out):
        sensor().orient(out, turned, side, cfg)
    return out


def windows_of(hours: Sequence[HourWindows], signals: Sequence[np.ndarray], origin: datetime) -> Windows:
    """The hours' windows as one model_pipeline Windows, on a clock of seconds since origin (an hour start)."""
    if not hours or not sum(len(h) for h in hours):
        samples = signals[0].shape[2] if signals else 0
        return Windows(np.zeros(0, np.int64), np.zeros(0, bool), np.zeros((0, 3, samples), np.float32))
    offsets = [int((h.hour - origin).total_seconds()) for h in hours]
    return Windows(time_s=np.concatenate([o + h.time_s for o, h in zip(offsets, hours)]).astype(np.int64),
                   worn=np.concatenate([h.worn for h in hours]),
                   signal=np.concatenate(list(signals)).astype(np.float32))
