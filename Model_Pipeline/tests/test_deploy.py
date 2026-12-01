"""deploy.py: a version goes live only when the engine serves it and its smoke test passes; else the one before."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from model_pipeline import deploy
from model_pipeline.core.errors import PipelineError
from model_pipeline.deploy import DeployFailed, Deployer, Engine, check_scores, records, smoke_hour
from model_pipeline.steps.register import active_version, set_active
from serving.chunks import ChunkStore

FAMILY = "parkinsons-risk"
PROBS = {"state_now": [[0.1, 0.1, 0.1, 0.4, 0.1, 0.1, 0.1]], "sleep_now": [[0.8, 0.2]]}


@pytest.fixture(autouse=True)
def sent(monkeypatch):
    """Alerts recorded, never sent; no GitHub summary file."""
    out = []
    monkeypatch.setattr(deploy, "notify", lambda subject, body, cfg=None: out.append(subject))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return out


def registry(tmp_path, *versions, active=1):
    family_dir = tmp_path / "registry" / FAMILY
    for v in versions:
        (family_dir / f"v{v}").mkdir(parents=True)
        (family_dir / f"v{v}" / "manifest.json").write_text(json.dumps(
            {"family": FAMILY, "version": v, "model_id": f"{FAMILY}-v{v}", "candidate": "window_logistic"}))
    set_active(str(family_dir), active)
    return str(family_dir)


class FakeEngine:
    """Serves what active.json names after `lag` checks, refuses some versions, and scores the smoke hour."""

    url = "https://engine.example"

    def __init__(self, family_dir, chunks, refuse=(), lag=1, body=None, code=200, denied=False):
        self.family_dir, self.chunks, self.refuse, self.lag = family_dir, chunks, set(refuse), lag
        self.body, self.code, self.denied = body, code, denied
        self.serving, self._seen, self._pending = active_version(family_dir), 0, None
        self.scored = []

    def model(self):
        if self.denied:
            raise DeployFailed("the engine refused the call (403)")
        wanted = active_version(self.family_dir)
        error = None
        if wanted != self.serving:
            if wanted in self.refuse:
                error = f"v{wanted} can't be served: its self-test failed"
            else:
                self._seen = self._seen + 1 if self._pending == wanted else 1
                self._pending = wanted
                if self._seen >= self.lag:
                    self.serving = wanted
        return {"ready": True, "version": self.serving, "model_id": f"{FAMILY}-v{self.serving}",
                "candidate": "window_logistic", "last_error": error, "http_status": 200}

    def score(self, patient, side, hours):
        hour = hours[0]
        worn = len(self.chunks.hour(patient, hour))
        self.scored.append((patient, side, hour, worn))
        body = self.body(self.serving, hour) if self.body else {
            "model_id": f"{FAMILY}-v{self.serving}", "version": self.serving, "candidate": "window_logistic",
            "hours": [{"hour": hour.isoformat(), "final": True, "worn": worn > 0, "worn_windows": 360 if worn else 0,
                       "probs": PROBS, "p_off": 0.3, "p_asleep": 0.2, "windows": None}]}
        return self.code, body, 42


def clock():
    """A clock 15 seconds on at every call, so waiting ends without sleeping."""
    state = {"t": datetime(2026, 12, 1, 12, 30, tzinfo=timezone.utc)}

    def now():
        state["t"] += timedelta(seconds=15)
        return state["t"]
    return now


def deployer(family_dir, engine, chunks, wait_seconds=600):
    return Deployer(family_dir, engine, chunks, sleep=lambda s: None, now=clock(), wait_seconds=wait_seconds)


@pytest.fixture
def chunks(tmp_path):
    return ChunkStore(str(tmp_path / "chunks"))


def test_a_deploy_goes_live_when_served_and_its_smoke_test_passes(tmp_path, chunks, sent):
    family_dir = registry(tmp_path, 1, 2, active=1)
    engine = FakeEngine(family_dir, chunks, lag=2)
    outcome = deployer(family_dir, engine, chunks).run("deploy", 2)
    assert outcome.ok and outcome.live == 2 and active_version(family_dir) == 2
    [record] = records(family_dir)
    assert (record["version"], record["status"], record["rollout_percent"], record["previous_version"]) == \
        (2, "active", 100, 1)
    assert record["checks"]["served"]["model_id"] == f"{FAMILY}-v2"
    assert record["checks"]["smoke"]["worn_windows"] == 360 and record["checks"]["smoke"]["p_off"] == 0.3
    patient, side, hour, worn = engine.scored[-1]
    assert (patient, side, worn) == ("deploy-smoke", "right", 6)        # the six chunks were there to score
    assert not (tmp_path / "chunks" / "deploy-smoke").exists()          # and are gone afterwards
    assert sent == ["[MedNOVA model] Deployed v2"]


def test_a_version_the_engine_refuses_is_rolled_back_to_the_one_before(tmp_path, chunks, sent):
    family_dir = registry(tmp_path, 1, 2, active=1)
    outcome = deployer(family_dir, FakeEngine(family_dir, chunks, refuse={2}), chunks).run("deploy", 2)
    assert not outcome.ok and outcome.live == 1 and active_version(family_dir) == 1
    failed, back = records(family_dir)
    assert (failed["version"], failed["status"], failed["rollout_percent"]) == (2, "failed", 0)
    assert "refused v2" in failed["error"]
    assert (back["version"], back["status"], back["action"]) == (1, "active", "auto_rollback")
    assert sent == ["[MedNOVA model] Deploy of v2 failed, rolled back to v1"]


def test_a_failed_smoke_test_rolls_back_too(tmp_path, chunks, sent):
    family_dir = registry(tmp_path, 1, 2, active=1)

    def broken_for_v2(version, hour):
        probs = {"state_now": [[0.9, 0.9, 0, 0, 0, 0, 0]]} if version == 2 else PROBS
        return {"version": version, "hours": [{"hour": hour.isoformat(), "worn": True, "worn_windows": 360,
                                                "probs": probs, "p_off": 0.3}]}
    outcome = deployer(family_dir, FakeEngine(family_dir, chunks, body=broken_for_v2), chunks).run("deploy", 2)
    assert not outcome.ok and outcome.live == 1 and active_version(family_dir) == 1
    assert "isn't a probability" in records(family_dir)[0]["error"]


def test_a_version_never_served_fails_after_the_wait(tmp_path, chunks):
    family_dir = registry(tmp_path, 1, 2, active=1)
    engine = FakeEngine(family_dir, chunks, lag=10_000)                 # never picks v2 up
    outcome = deployer(family_dir, engine, chunks, wait_seconds=120).run("deploy", 2)
    assert not outcome.ok and active_version(family_dir) == 1
    assert "not served after 120 s" in records(family_dir)[0]["error"]


def test_with_nothing_to_go_back_to_a_failure_says_so(tmp_path, chunks, sent):
    family_dir = registry(tmp_path, 1, active=1)
    outcome = deployer(family_dir, FakeEngine(family_dir, chunks, code=500, body=lambda v, h: {"detail": "boom"}),
                       chunks).run("verify")
    assert not outcome.ok and outcome.live is None and len(records(family_dir)) == 1
    assert sent == ["[MedNOVA model] Deploy of v1 failed"]


def test_verify_checks_a_new_release_once_and_falls_back_to_the_last_live_version(tmp_path, chunks, sent):
    family_dir = registry(tmp_path, 1, 2, 3, active=1)
    run = deployer(family_dir, FakeEngine(family_dir, chunks), chunks).run
    assert run("verify").ok                                             # the first record: v1
    assert run("verify").attempts == []                                 # v1 already passed: nothing to do
    set_active(family_dir, 3)                                           # a training run released v3
    engine = FakeEngine(family_dir, chunks, refuse={3})
    engine.serving = 1
    outcome = deployer(family_dir, engine, chunks).run("verify")
    # Back to v1, the last version that passed, not v2, which never went live.
    assert outcome.live == 1 and active_version(family_dir) == 1
    assert sent == ["[MedNOVA model] Deploy of v3 failed, rolled back to v1"]   # no email for a passed verify


def test_a_rollback_goes_to_the_version_before_unless_told_which(tmp_path, chunks, sent):
    family_dir = registry(tmp_path, 1, 2, 3, active=3)
    assert deployer(family_dir, FakeEngine(family_dir, chunks), chunks).run("rollback").live == 2
    assert active_version(family_dir) == 2
    assert deployer(family_dir, FakeEngine(family_dir, chunks), chunks).run("rollback", 1).live == 1
    assert sent == ["[MedNOVA model] Rolled back to v2", "[MedNOVA model] Rolled back to v1"]


def test_a_rollback_needs_an_earlier_version(tmp_path, chunks):
    family_dir = registry(tmp_path, 1, active=1)
    with pytest.raises(PipelineError, match="nothing to roll back to"):
        deployer(family_dir, FakeEngine(family_dir, chunks), chunks).run("rollback")


def test_a_version_not_in_the_registry_changes_nothing(tmp_path, chunks):
    family_dir = registry(tmp_path, 1, active=1)
    with pytest.raises(PipelineError, match="v5 isn't in the registry"):
        deployer(family_dir, FakeEngine(family_dir, chunks), chunks).run("deploy", 5)
    assert active_version(family_dir) == 1 and records(family_dir) == []


def test_an_engine_that_turns_the_deploy_away_changes_nothing(tmp_path, chunks):
    # A missing grant must not look like a broken model, or every release would be rolled back.
    family_dir = registry(tmp_path, 1, 2, active=1)
    with pytest.raises(PipelineError, match="nothing changed"):
        deployer(family_dir, FakeEngine(family_dir, chunks, denied=True), chunks).run("deploy", 2)
    assert active_version(family_dir) == 1 and records(family_dir) == []


def test_unwritable_smoke_chunks_change_nothing(tmp_path, chunks):
    family_dir = registry(tmp_path, 1, 2, active=1)

    class ReadOnly(ChunkStore):
        def put(self, *args, **kwargs):
            raise PermissionError("403")
    store = ReadOnly(str(tmp_path / "chunks"))
    with pytest.raises(PipelineError, match="can't be written"):
        deployer(family_dir, FakeEngine(family_dir, store), store).run("deploy", 2)
    assert active_version(family_dir) == 1


# ---- the pieces ---------------------------------------------------------------------------------

def answer(version=2, **hour):
    h = {"hour": "2026-12-01T10:00:00+00:00", "worn": True, "worn_windows": 360, "probs": PROBS, "p_off": 0.3}
    h.update(hour)
    return {"version": version, "hours": [h]}


HOUR = datetime(2026, 12, 1, 10, tzinfo=timezone.utc)


def test_a_good_answer_passes_the_smoke_checks():
    assert check_scores(answer(), 2, HOUR) == {"worn_windows": 360, "labels": ["sleep_now", "state_now"],
                                               "p_off": 0.3}


@pytest.mark.parametrize("body, message", [
    (answer(version=1), "scored with v1"),
    (answer(worn=False, worn_windows=0), "not worn"),
    (answer(probs={"state_now": [[0.5, 0.6]]}), "isn't a probability"),
    (answer(probs={"state_now": [[float("nan"), 1.0]]}), "isn't a probability"),
    (answer(probs={}), "no probabilities"),
    (answer(p_off=1.5), "not a probability"),
    (answer(hour="2026-12-01T09:00:00+00:00"), "asked for"),
    ({"version": 2, "hours": []}, "0 hours"),
])
def test_a_bad_answer_fails_the_smoke_checks(body, message):
    with pytest.raises(DeployFailed, match=message):
        check_scores(body, 2, HOUR)


def test_the_smoke_hour_has_ended_with_its_grace_period():
    now = datetime(2026, 12, 1, 12, 5, tzinfo=timezone.utc)
    assert smoke_hour(now) == datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
    assert smoke_hour(now) + timedelta(hours=1, minutes=15) <= now


def test_the_engine_client_sends_the_token_and_names_a_missing_grant():
    calls = []

    class Session:
        headers = {}

        def get(self, url, timeout):
            calls.append((url, dict(self.headers)))
            return SimpleNamespace(status_code=403, json=lambda: {"detail": "forbidden"})
    engine = Engine("https://engine.example/", "id-token", session=Session())
    with pytest.raises(DeployFailed, match="run.invoker"):
        engine.model()
    assert calls == [("https://engine.example/v1/model", {"Authorization": "Bearer id-token"})]


def test_a_cold_engine_is_not_ready_rather_than_an_error():
    class Session:
        headers = {}

        def get(self, url, timeout):
            return SimpleNamespace(status_code=503, json=lambda: (_ for _ in ()).throw(ValueError("html")))
    assert Engine("https://e", "t", session=Session()).model() == {"ready": False, "http_status": 503}
