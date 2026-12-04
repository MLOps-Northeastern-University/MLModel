"""The engine serving a model that reads doses, check-ins and the patient (the transformer)."""
import logging
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model_pipeline.core.data import Dataset, Windows
from model_pipeline.models.motor_causal_transformer.model import MotorCausalTransformer
from model_pipeline.steps.export import LEDD_FILE
from serving.doses import Dose
from serving.loader import BundleError, ModelHolder, load_version
from serving.scoring import CheckIn, Patient, Scorer
from serving.settings import Settings
from tests.serving.helpers import FAMILY, SPEC, activate, publish
from tests.serving.test_scoring import DAY, HOUR, PATIENT, record

H = 3600
LEDD_YAML = Path(__file__).resolve().parents[3] / "Data_Pipeline" / "config" / "ledd.yaml"
TINY = {"network": {"movement_params": {"hidden_dim": 16, "output_dim": 16}, "d_model": 16, "dropout": 0.1,
                    "decoder": {"heads": 2, "query_block": 32}, "heads": {"hidden": 8}},
        "pretrain": {"epochs": 0}, "diary": {"max_epochs": 1, "chunk_h": 4, "eval_past_h": [1]},
        "final_epochs": 1, "score_past_h": 2, "baseline": {"mode": "none"}}


def tiny_transformer():
    """A tiny transformer fitted on made-up windows, doses and patients."""
    rng = np.random.default_rng(0)
    windows, hours, labels = {}, [], []
    for pid in ("A", "B"):
        t = np.arange(0, 8 * H, 120.0)
        states = np.tile([0.0, 1.0], 4)
        signal = rng.normal(size=(len(t), 3, 300)).astype(np.float32) * 0.1
        signal += states[(t // H).astype(int)][:, None, None] * 0.6
        windows[pid] = Windows(t, np.ones(len(t), bool), signal)
        for h in range(8):
            hours.append({"participant_id": pid, "hour_index": h})
            labels.append({"state_now": states[h], "sleep_now": 0.0, "tremor_now": float(states[h] == 0)})
    events = pd.DataFrame([{"participant_id": "A", "time_s": 2 * H + 30.0, "kind": "dose", "ledd": 100.0,
                            "source": "on_time", "kinesia_score": np.nan, "tremor_score": np.nan}])
    patients = pd.DataFrame({"participant_id": ["A", "B"], "more_affected_side": [True, True], "dbs": [False, True]})
    data = Dataset(SPEC, pd.DataFrame(hours), pd.DataFrame(labels), windows=windows, events=events, patients=patients)
    return MotorCausalTransformer(["state", "sleep", "tremor"], ["now"], params=TINY, spec=SPEC).fit(data, seed=0)


@pytest.fixture
def model():
    # Per test: the stand-in harnet10 (conftest) must be in place before it trains.
    return tiny_transformer()


@pytest.fixture
def engine(tmp_path, model):
    folder = publish(tmp_path / "registry", 1, model)
    shutil.copy2(LEDD_YAML, folder / LEDD_FILE)
    activate(tmp_path / "registry", 1)
    settings = Settings(str(tmp_path / "registry"), FAMILY, None, tmp_path / "cache", 60)
    holder = ModelHolder(settings)
    holder.refresh()
    from serving.chunks import ChunkStore
    chunks = ChunkStore(str(tmp_path / "chunks"))
    return Scorer(holder, chunks, store_root=str(tmp_path / "store")), chunks, holder, settings


def test_the_engine_loads_the_transformer_with_its_ledd_table(engine):
    _, _, holder, _ = engine
    served = holder.get()
    assert served.candidate == "motor_causal_transformer" and set(served.needs) == {"windows", "events", "patients"}
    assert served.ledd is not None and served.ledd.drug("Sinemet").id == "levodopa_ir"


def test_a_model_reading_doses_without_its_ledd_table_is_refused(engine, tmp_path):
    _, _, _, settings = engine
    (tmp_path / "registry" / FAMILY / "v1" / LEDD_FILE).unlink()
    shutil.rmtree(settings.cache_dir / "bundles", ignore_errors=True)
    with pytest.raises(BundleError, match="no ledd.yaml"):
        load_version(settings, 1)


def test_doses_check_ins_and_dbs_reach_the_model(engine):
    scorer, chunks, _, _ = engine
    record(chunks, 5)
    hours, now = [DAY + 3 * HOUR], DAY + 6 * HOUR
    plain = scorer.score(PATIENT, hours, now=now).hours[0]
    doses = [Dose(DAY + 2 * HOUR + timedelta(minutes=20), "Sinemet", "25/100 mg")]
    check_ins = [CheckIn(DAY + 2 * HOUR + timedelta(minutes=50), kinesia=-2, tremor=1)]
    with_events = scorer.score(PATIENT, hours, now=now, doses=doses, check_ins=check_ins).hours[0]
    with_dbs = scorer.score(Patient(PATIENT.id, PATIENT.affected_side, dbs=True), hours, now=now).hours[0]
    assert plain.worn_windows == with_events.worn_windows == 360
    for hour in (plain, with_events, with_dbs):
        assert {"p_off", "p_dyskinetic", "p_asleep", "p_any_tremor", "tremor_score"} <= set(hour.outputs)
        assert np.isclose(sum(hour.probs["state_now"]), 1.0)
    assert with_events.probs != plain.probs and with_dbs.probs != plain.probs


def test_an_unknown_drug_is_left_out_with_a_warning_and_the_hour_still_scored(engine, caplog):
    scorer, chunks, _, _ = engine
    record(chunks, 4)
    with caplog.at_level(logging.WARNING):
        hour = scorer.score(PATIENT, [DAY + 3 * HOUR], now=DAY + 5 * HOUR,
                            doses=[Dose(DAY + 2 * HOUR, "Mystery pill", "5 mg")]).hours[0]
    assert hour.probs is not None
    assert any("Mystery pill" in r.getMessage() and "left out" in r.getMessage() for r in caplog.records)
