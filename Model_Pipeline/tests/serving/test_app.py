from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from model_pipeline.core.errors import ConfigError
from serving.app import create_app
from serving.chunks import ChunkStore, encode_chunk
from serving.loader import ModelHolder
from serving.scoring import Scorer
from serving.settings import Settings
from tests.serving.helpers import FAMILY, activate, publish, trained

HOUR = timedelta(hours=1)


@pytest.fixture
def parts(tmp_path):
    settings = Settings(str(tmp_path / "registry"), FAMILY, None, tmp_path / "cache", 60,
                        chunks=str(tmp_path / "chunks"), store=str(tmp_path / "store"))
    holder = ModelHolder(settings)
    scorer = Scorer(holder, ChunkStore(settings.chunks), settings.store)
    return settings, holder, scorer


@pytest.fixture
def released(parts):
    settings, holder, scorer = parts
    publish(settings.registry, 1, trained(targets=("state", "sleep", "tremor")))
    activate(settings.registry, 1)
    return parts


def a_recent_hour(chunks, patient="p1"):
    """The last full hour, worn throughout, in ten-minute chunks."""
    hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - 2 * HOUR
    rng = np.random.default_rng(0)
    for k in range(6):
        g = rng.normal(scale=0.05, size=(60_000, 3))
        g[:, 0] -= 0.9
        start = int((hour + timedelta(minutes=10 * k)).timestamp() * 1000)
        chunks.put(patient, encode_chunk(start, 100, 1000, np.round(g * 1000).astype(np.int16)), worn_minutes=10)
    return hour


def test_a_released_model_is_ready_and_scores_an_hour(released):
    settings, holder, scorer = released
    hour = a_recent_hour(scorer.chunks)
    with TestClient(create_app(holder=holder, scorer=scorer)) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").status_code == 200
        model = client.get("/v1/model").json()
        assert model["model_id"] == f"{FAMILY}-v1" and model["needs"] == ["windows"]
        r = client.post("/v1/score", json={"patient": {"id": "p1", "affected_side": "right"},
                                           "hours": [hour.isoformat()]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["model_id"], body["version"], body["candidate"]) == (f"{FAMILY}-v1", 1, "window_logistic")
    scored = body["hours"][0]
    assert scored["final"] and scored["worn"] and scored["worn_windows"] == 360
    assert set(scored["probs"]) == {"state_now", "sleep_now", "tremor_now"}
    assert 0 <= scored["p_off"] <= 1 and 0 <= scored["p_asleep"] <= 1 and 0 <= scored["p_any_tremor"] <= 1


def test_doses_check_ins_and_dbs_are_taken_and_ignored_by_a_model_that_doesnt_read_them(released):
    settings, holder, scorer = released
    hour = a_recent_hour(scorer.chunks)
    body = {"patient": {"id": "p1", "affected_side": "right"}, "hours": [hour.isoformat()]}
    extra = {"patient": {"id": "p1", "affected_side": "right", "dbs": True},
             "doses": [{"taken_at": (hour - HOUR).isoformat(), "name": "Sinemet", "dose": "25/100 mg"}],
             "check_ins": [{"answered_at": (hour - HOUR).isoformat(), "kinesia": -1, "tremor": 0}]}
    with TestClient(create_app(holder=holder, scorer=scorer)) as client:
        plain = client.post("/v1/score", json=body)
        given = client.post("/v1/score", json={**body, **extra})
    assert plain.status_code == given.status_code == 200, given.text
    assert plain.json()["hours"][0]["probs"] == given.json()["hours"][0]["probs"]


def test_before_a_model_is_loaded_it_isnt_ready_and_scoring_waits(parts):
    _, holder, scorer = parts
    with TestClient(create_app(holder=holder, scorer=scorer)) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert client.get("/v1/model").json()["ready"] is False
        r = client.post("/v1/score", json={"patient": {"id": "p1", "affected_side": "left"},
                                           "hours": ["2026-11-28T10:00:00Z"]})
    assert r.status_code == 503 and "no model loaded" in r.json()["detail"]


@pytest.mark.parametrize("body", [
    {"patient": {"id": "p1"}, "hours": ["2026-11-28T10:00:00"]},                       # no time zone
    {"patient": {"id": "../etc", "affected_side": "left"}, "hours": ["2026-11-28T10:00:00Z"]},   # not an id
    {"patient": {"id": "p1", "affected_side": "up"}, "hours": ["2026-11-28T10:00:00Z"]},
    {"patient": {"id": "p1"}, "hours": []},
    {"patient": {"id": "p1"}, "hours": ["2026-11-28T10:00:00Z"] * 73},
    {"patient": {"id": "p1"}, "hours": ["2026-11-28T10:00:00Z"], "extra": 1},
    # Doses and check-ins: a time zone, a name, and answers in range
    {"patient": {"id": "p1"}, "hours": ["2026-11-28T10:00:00Z"],
     "doses": [{"taken_at": "2026-11-28T09:00:00", "name": "Sinemet", "dose": "100 mg"}]},
    {"patient": {"id": "p1"}, "hours": ["2026-11-28T10:00:00Z"],
     "doses": [{"taken_at": "2026-11-28T09:00:00Z", "name": "", "dose": "100 mg"}]},
    {"patient": {"id": "p1"}, "hours": ["2026-11-28T10:00:00Z"],
     "check_ins": [{"answered_at": "2026-11-28T09:00:00Z", "kinesia": 4}]},
    {"patient": {"id": "p1"}, "hours": ["2026-11-28T10:00:00Z"],
     "check_ins": [{"answered_at": "2026-11-28T09:00:00Z", "tremor": -1}]},
    {"patient": {"id": "p1", "dbs": "yes"}, "hours": ["2026-11-28T10:00:00Z"]},
])
def test_a_malformed_request_is_refused_before_scoring(released, body):
    _, holder, scorer = released
    with TestClient(create_app(holder=holder, scorer=scorer)) as client:
        assert client.post("/v1/score", json=body).status_code == 422


def test_a_request_it_cant_score_says_why(released):
    _, holder, scorer = released
    with TestClient(create_app(holder=holder, scorer=scorer)) as client:
        no_side = client.post("/v1/score", json={"patient": {"id": "p1"}, "hours": ["2026-11-28T10:00:00Z"]})
        future = client.post("/v1/score", json={"patient": {"id": "p1", "affected_side": "left"},
                                                "hours": ["2099-01-01T00:00:00Z"]})
    assert no_side.status_code == 422 and "affected side" in no_side.json()["detail"]
    assert future.status_code == 422 and "hasn't started" in future.json()["detail"]


def test_an_unexpected_failure_is_logged_and_answered_without_details(released, monkeypatch):
    _, holder, scorer = released

    def boom(*args, **kwargs):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(scorer, "score", boom)
    with TestClient(create_app(holder=holder, scorer=scorer)) as client:
        r = client.post("/v1/score", json={"patient": {"id": "p1", "affected_side": "left"},
                                           "hours": ["2026-11-28T10:00:00Z"]})
    assert r.status_code == 500 and r.json() == {"detail": "scoring failed"}


def test_serving_needs_both_stores_and_a_sane_grace_period():
    base = {"MODEL_REGISTRY": "gs://r"}
    with pytest.raises(ConfigError, match="ENGINE_CHUNKS"):
        Settings.from_env(base, serving=True)
    with pytest.raises(ConfigError, match="ENGINE_STORE"):
        Settings.from_env({**base, "ENGINE_CHUNKS": "gs://c"}, serving=True)
    s = Settings.from_env({**base, "ENGINE_CHUNKS": "gs://c", "ENGINE_STORE": "gs://s", "ENGINE_GRACE_MINUTES": "5"},
                          serving=True)
    assert (s.chunks, s.store, s.grace_minutes) == ("gs://c", "gs://s", 5)
    assert Settings.from_env(base).grace_minutes == 15
    with pytest.raises(ConfigError, match="ENGINE_GRACE_MINUTES"):
        Settings.from_env({**base, "ENGINE_GRACE_MINUTES": "-1"})
