from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from serving.chunks import ChunkRef, encode_chunk
from serving.windows import (config_key, cut_hour, data_config, orient, sensor, turned_by_window, windows_of)

HOUR = datetime(2026, 11, 28, 10, tzinfo=timezone.utc)
HOUR_MS = int(HOUR.timestamp() * 1000)
CPG = 1000
CFG = data_config()


def stored(start_ms, g, worn_minutes=10, rate=100):
    """A chunk of these samples (n, 3) in g, as the store would hand it over."""
    counts = np.round(np.asarray(g) * CPG).astype(np.int16)
    data = encode_chunk(start_ms, rate, CPG, counts)
    return ChunkRef(f"x/{start_ms}", start_ms, rate, len(counts), worn_minutes), data


def moving(seconds, rate=100, seed=0, along=-0.9):
    """A wrist at rest with a little movement; along-arm axis X mostly at `along` g."""
    rng = np.random.default_rng(seed)
    g = rng.normal(scale=0.05, size=(seconds * rate, 3))
    g[:, 0] += along
    return g


def test_an_hour_is_cut_as_the_data_pipeline_cuts_its_samples():
    first = moving(600, seed=1)
    second = moving(600, seed=2)
    chunks = [stored(HOUR_MS, first), stored(HOUR_MS + 600_000, second)]
    got = cut_hour(HOUR, chunks, CFG)
    # The same samples, through sensor.hour_windows directly.
    g = np.round(np.concatenate([first, second]) * CPG) / CPG
    t = np.arange(len(g)) / 100
    want = sensor().hour_windows(pd.DataFrame({"Time": t, "X": g[:, 0], "Y": g[:, 1], "Z": g[:, 2]}), 0, CFG)
    np.testing.assert_array_equal(got.time_s, want["time_s"])
    np.testing.assert_allclose(got.signal, want["signal"], atol=1e-6)
    np.testing.assert_allclose(got.mean, want["mean"], atol=1e-9)
    assert len(got) == 120 and got.time_s[0] == 0 and got.time_s[-1] == 1190
    assert got.worn.all() and got.chunks == (str(HOUR_MS), str(HOUR_MS + 600_000))


def test_each_window_takes_the_wear_of_its_chunk_and_samples_outside_the_hour_are_left_out():
    chunks = [stored(HOUR_MS - 300_000, moving(600, seed=1)),           # 09:55-10:05: half of it in this hour
              stored(HOUR_MS + 300_000, moving(600, seed=2), worn_minutes=2)]   # 10:05-10:15, mostly off
    got = cut_hour(HOUR, chunks, CFG)
    assert got.time_s.min() >= 0 and got.time_s.max() < 15 * 60
    early = got.time_s < 300
    assert got.worn[early].all() and not got.worn[~early & (got.time_s > 310)].any()


def test_an_hour_with_no_chunks_has_no_windows():
    got = cut_hour(HOUR, [], CFG)
    assert len(got) == 0 and got.signal.shape == (0, 3, 300) and got.worn.dtype == bool


def test_orientation_is_decided_per_wear_bout_across_hours():
    # 10:00-10:20 worn the usual way (X negative).
    usual = cut_hour(HOUR, [stored(HOUR_MS, moving(1200, along=-0.9))], CFG)
    # Back on at 11:00, 40 minutes later, so a new bout, turned round (X positive) until 11:59.
    turned_round = cut_hour(HOUR + timedelta(hours=1),
                            [stored(HOUR_MS + 3_600_000, moving(3540, along=0.9), worn_minutes=59)], CFG)
    # 12:00-12:10 carries straight on (no gap): the same bout, so the same decision, though X alone is negative.
    carried_on = cut_hour(HOUR + timedelta(hours=2), [stored(HOUR_MS + 7_200_000, moving(600, along=-0.2))], CFG)
    hours = [(h.hour, h.time_s, h.worn, h.mean) for h in (usual, turned_round, carried_on)]
    decided = turned_by_window(hours, CFG)
    assert not decided[0].any() and decided[1].all() and decided[2].all()
    # Judged alone, the last hour would read the usual way: it's the bout that decides.
    assert not turned_by_window(hours[2:], CFG)[0].any()
    assert turned_by_window([], CFG) == []


def test_orient_flips_a_turned_watch_and_mirrors_a_left_wrist_without_touching_the_original():
    hour = cut_hour(HOUR, [stored(HOUR_MS, moving(60, along=0.9))], CFG)
    turned = np.ones(len(hour), bool)
    right = orient(hour.signal, turned, "right", CFG)
    left = orient(hour.signal, turned, "left", CFG)
    axis, mirror = CFG["orientation"]["along_arm_axis"], CFG["orientation"]["mirror_axis"]
    np.testing.assert_allclose(right[:, axis], -hour.signal[:, axis])
    np.testing.assert_allclose(left[:, mirror], -right[:, mirror])
    assert not np.shares_memory(right, hour.signal)


def test_windows_of_puts_the_hours_on_one_clock():
    a = cut_hour(HOUR, [stored(HOUR_MS, moving(60))], CFG)
    b = cut_hour(HOUR + timedelta(hours=2), [stored(HOUR_MS + 7_200_000, moving(60))], CFG)
    w = windows_of([a, b], [a.signal, b.signal], origin=HOUR - timedelta(hours=1))
    assert w.time_s[0] == 3600 and w.time_s[len(a)] == 3 * 3600 and len(w) == len(a) + len(b)
    assert windows_of([], [], HOUR).signal.shape[0] == 0


def test_the_config_key_changes_with_the_config():
    assert config_key(CFG) == config_key(data_config())
    other = {**CFG, "orientation": {**CFG["orientation"], "rewear_gap_minutes": 45}}
    assert config_key(other) != config_key(CFG)


@pytest.fixture(autouse=True)
def _no_side_effects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
