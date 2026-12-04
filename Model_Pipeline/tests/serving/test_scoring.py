from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from model_pipeline.core.data import Dataset
from serving.chunks import ChunkStore, encode_chunk
from serving.loader import ModelHolder
from serving.scoring import InputsMissing, Patient, Scorer, ScoringError
from serving.settings import Settings
from serving.store import HourRecord, HourStore
from serving.windows import cut_hour, orient, turned_by_window, windows_of
from tests.serving.helpers import FAMILY, SPEC, activate, publish, trained

DAY = datetime(2026, 11, 28, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
CPG = 1000
BASELINE = {"mode": "rolling", "window_h": 4, "warmup_h": 1}
TARGETS = ("state", "sleep", "tremor")
PATIENT = Patient("p1", affected_side="right")


@pytest.fixture
def engine(tmp_path):
    """A registry with one released model, a chunk store, and the engine's scorer over them."""
    def make(baseline=BASELINE):
        publish(tmp_path / "registry", 1, trained(baseline=baseline, targets=TARGETS))
        activate(tmp_path / "registry", 1)
        holder = ModelHolder(Settings(str(tmp_path / "registry"), FAMILY, None, tmp_path / "cache", 60))
        holder.refresh()
        chunks = ChunkStore(str(tmp_path / "chunks"))
        return Scorer(holder, chunks, store_root=str(tmp_path / "store")), chunks, holder.get().model
    return make


def record(chunks, hours, seed=0):
    """Ten-minute chunks of a worn wrist through these hours; each hour moves a little differently."""
    rng = np.random.default_rng(seed)
    for h in range(hours):
        for k in range(6):
            start = DAY + HOUR * h + timedelta(minutes=10 * k)
            g = rng.normal(scale=0.03 + 0.02 * (h % 3), size=(600 * 100, 3))
            g[:, 0] -= 0.9
            counts = np.round(g * CPG).astype(np.int16)
            chunks.put(PATIENT.id, encode_chunk(int(start.timestamp() * 1000), 100, CPG, counts), worn_minutes=10)


def every_window_at_once(model, chunks, hours, cfg):
    """The reference: every hour's windows built and scored in one go, as the Backend's scoring did."""
    cut = [cut_hour(DAY + HOUR * h, [(r, chunks.read(r)) for r in chunks.hour(PATIENT.id, DAY + HOUR * h)], cfg)
           for h in range(hours)]
    turned = turned_by_window([(c.hour, c.time_s, c.worn, c.mean) for c in cut], cfg)
    windows = windows_of(cut, [orient(c.signal, t, PATIENT.affected_side, cfg) for c, t in zip(cut, turned)], DAY)
    table = pd.DataFrame({"participant_id": [PATIENT.id] * hours, "hour_index": range(hours)})
    return model.predict(Dataset(SPEC, table, pd.DataFrame(index=table.index), windows={PATIENT.id: windows}))


def test_hours_scored_one_by_one_from_the_kept_past_match_scoring_every_window_at_once(engine):
    scorer, chunks, model = engine()
    record(chunks, 8)
    for h in range(5):                                # the hours 0-4 as they ended, one call each
        scorer.score(PATIENT, [DAY + HOUR * h], now=DAY + HOUR * (h + 1) + timedelta(minutes=20))
    got = scorer.score(PATIENT, [DAY + HOUR * h for h in (5, 6, 7)], now=DAY + HOUR * 8 + timedelta(minutes=20))
    want = every_window_at_once(model, chunks, 8, scorer.cfg)
    assert [s.hour for s in got.hours] == [DAY + HOUR * h for h in (5, 6, 7)]
    for i, h in enumerate((5, 6, 7)):
        for label in model.labels:
            np.testing.assert_allclose(got.hours[i].probs[label], want.probs[label][h], atol=2e-6)
        assert got.hours[i].outputs["p_off"] == pytest.approx(float(want.p_state("state_now", "off")[h]), abs=2e-6)
        assert got.hours[i].final and got.hours[i].worn_windows == 360
    assert (got.model_id, got.version, got.candidate) == (f"{FAMILY}-v1", 1, "window_logistic")


def test_the_current_hour_is_scored_so_far_and_kept_only_once_it_has_ended(engine):
    scorer, chunks, _ = engine()
    record(chunks, 2)
    store = scorer.store_for(scorer.holder.get())
    hour = DAY + HOUR
    so_far = scorer.score(PATIENT, [hour], now=hour + timedelta(minutes=30)).hours[0]
    assert not so_far.final and so_far.worn_windows == 360 and set(so_far.outputs) == {
        "p_off", "p_dyskinetic", "p_asleep", "p_any_tremor", "tremor_score"}
    assert store.get(PATIENT.id, hour) is None
    ended = scorer.score(PATIENT, [hour], now=hour + HOUR + timedelta(minutes=16)).hours[0]
    kept = store.get(PATIENT.id, hour)
    assert ended.final and kept.final and kept.has_sums and kept.count == 360 and kept.side == "right"
    assert store.get(PATIENT.id, DAY) is not None     # the hour before, cut as its past, is kept too


def test_each_worn_window_comes_back_and_they_average_to_the_hour(engine):
    """The care portal's timeline zooms in to single windows: each hour carries its worn windows'
    P(OFF) if awake and P(asleep), and the hour's own are their averages, as the model builds them."""
    scorer, chunks, _ = engine()
    record(chunks, 2)
    hour = scorer.score(PATIENT, [DAY + HOUR], now=DAY + 3 * HOUR).hours[0]
    windows = hour.windows

    assert len(windows["t"]) == len(windows["p_off"]) == len(windows["p_asleep"]) == hour.worn_windows == 360
    assert windows["t"] == sorted(windows["t"]) and 0 <= windows["t"][0] and windows["t"][-1] < 3600
    assert np.mean(windows["p_off"]) == pytest.approx(hour.outputs["p_off"], abs=1e-3)
    assert np.mean(windows["p_asleep"]) == pytest.approx(hour.outputs["p_asleep"], abs=1e-3)
    # Dyskinesia and tremor per window too, and they average to the hour's like P(OFF).
    assert len(windows["p_dyskinetic"]) == len(windows["p_any_tremor"]) == len(windows["tremor"]) == 360
    assert np.mean(windows["p_dyskinetic"]) == pytest.approx(hour.outputs["p_dyskinetic"], abs=1e-3)
    assert np.mean(windows["p_any_tremor"]) == pytest.approx(hour.outputs["p_any_tremor"], abs=1e-3)
    assert np.mean(windows["tremor"]) == pytest.approx(hour.outputs["tremor_score"], abs=1e-3)
    assert all(0 <= v <= 2 for v in windows["tremor"])
    assert hour.to_dict()["windows"] == windows

    so_far = scorer.score(PATIENT, [DAY + HOUR], now=DAY + HOUR + timedelta(minutes=30)).hours[0]
    assert len(so_far.windows["t"]) == 360          # the chunks already cover the hour; the scores are so far


def test_an_hour_with_no_worn_window_has_no_scores(engine):
    scorer, chunks, _ = engine()
    record(chunks, 1)
    empty = scorer.score(PATIENT, [DAY + 3 * HOUR], now=DAY + 5 * HOUR).hours[0]
    assert empty.worn_windows == 0 and empty.probs is None and empty.outputs == {} and empty.windows is None
    assert empty.to_dict()["worn"] is False


def test_a_model_without_the_baseline_scores_and_keeps_no_sums(engine):
    scorer, chunks, _ = engine({"mode": "none"})
    record(chunks, 2)
    got = scorer.score(PATIENT, [DAY, DAY + HOUR], now=DAY + 3 * HOUR)
    assert all(h.final and h.probs for h in got.hours)
    assert not scorer.store_for(scorer.holder.get()).get(PATIENT.id, DAY).has_sums


def test_requests_it_cant_score_are_refused(engine):
    scorer, chunks, _ = engine()
    now = DAY + 10 * HOUR
    with pytest.raises(InputsMissing, match="affected side"):
        scorer.score(Patient("p1"), [DAY], now=now)
    for hours, match in (([], "no hours"), ([DAY + 11 * HOUR], "hasn't started"),
                         ([DAY - HOUR * k for k in range(73)], "at most"),
                         ([datetime(2026, 11, 28, 3)], "time zone")):
        with pytest.raises(ScoringError, match=match):
            scorer.score(PATIENT, hours, now=now)


def test_the_store_keeps_records_whole_and_knows_when_their_sums_are_stale(tmp_path):
    store = HourStore(str(tmp_path / "store"), "key-a")
    rec = HourRecord(DAY, np.array([0, 10]), np.array([True, False]), np.zeros((2, 3)), ("c1",), final=True,
                     turned=np.array([False, False]), side="right", count=1.0, s1=np.ones(4), s2=np.ones(4) * 2)
    store.put("p1", rec)
    fresh = HourStore(str(tmp_path / "store"), "key-a").get("p1", DAY)   # from disk, not memory
    np.testing.assert_array_equal(fresh.time_s, rec.time_s)
    assert fresh.chunks == ("c1",) and fresh.final and fresh.count == 1.0 and fresh.side == "right"
    assert fresh.sums_valid_for(np.array([False, False]), "right")
    assert not fresh.sums_valid_for(np.array([True, False]), "right")    # the bout was re-decided
    assert not fresh.sums_valid_for(np.array([False, False]), "left")
    assert HourStore(str(tmp_path / "store"), "key-b").get("p1", DAY) is None   # another key: never mixed
    path = tmp_path / "store" / "key-a" / "p1" / "20261128T00.npz"
    path.write_bytes(b"damaged")
    assert HourStore(str(tmp_path / "store"), "key-a").get("p1", DAY) is None
    store.delete_patient("p1")
    assert store.get("p1", DAY) is None and not (tmp_path / "store" / "key-a" / "p1").exists()


def test_the_store_writes_to_a_bucket_without_asking_for_the_bucket(monkeypatch):
    # memory:// stands in for gs://, where makedirs looks up the whole bucket: the engine's grants
    # (engine-store/ only, infra/engine.tf) refuse that, so a record must be written without it.
    import fsspec
    fs = fsspec.filesystem("memory")

    def refused(*args, **kwargs):
        raise PermissionError("storage.buckets.get denied")

    monkeypatch.setattr(fs, "makedirs", refused)
    rec = HourRecord(DAY, np.array([0]), np.array([True]), np.zeros((1, 3)), ("c1",), final=True)
    HourStore("memory://watch/engine-store", "key-a").put("p1", rec)
    try:
        assert HourStore("memory://watch/engine-store", "key-a").get("p1", DAY).chunks == ("c1",)
    finally:
        fs.rm("/watch", recursive=True)
