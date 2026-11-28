import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from model_pipeline.core.data import Dataset, Windows, WindowSpec
from model_pipeline.core.errors import ConfigError
from model_pipeline.models.motor_causal_transformer import harnet as harnet_module
from model_pipeline.models.window_classifier import WindowLogistic
from model_pipeline.steps.export import folder_sha256
from serving import loader
from serving.loader import BundleError, ModelHolder, NotReady, self_test
from serving.settings import Settings

H = 3600
SPEC = WindowSpec(version=1, seconds=10, rate_hz=30, axes=3)
FAMILY = "parkinsons-risk"


class Fake(nn.Module):
    """Stands in for harnet10: the window's mean per axis, spread over 1,024 features."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Linear(3, 1024)

    def forward(self, x):
        return self.proj(x.mean(-1)).unsqueeze(-1)


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch):
    """CPU, the fake harnet10 ("fake-weights"), and the variables the loader sets restored afterwards."""
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    monkeypatch.setenv("MODEL_FEATURE_CACHE", str(tmp_path / "features"))
    monkeypatch.delenv("MODEL_HARNET_HUB", raising=False)
    monkeypatch.setattr(harnet_module.Harnet10, "load",
                        classmethod(lambda cls, hub, device="cpu", batch_size=2048: cls(Fake(), "fake-weights")))


@pytest.fixture
def settings(tmp_path):
    return Settings(registry=str(tmp_path / "registry"), family=FAMILY, harnet_source=None,
                    cache_dir=tmp_path / "cache", refresh_seconds=60)


def trained(seed=0, baseline="none"):
    """A small window_logistic, fitted on made-up windows whose movement follows the state."""
    rng = np.random.default_rng(seed)
    windows, hours, labels = {}, [], []
    for pid in ("A", "B"):
        t = np.arange(0, 4 * H, 120.0)
        states = np.array([0.0, 3.0, 0.0, 3.0])
        signal = rng.normal(size=(len(t), 3, 300)).astype(np.float32) * 0.1
        signal += states[(t // H).astype(int)][:, None, None] * 0.2
        windows[pid] = Windows(t, np.ones(len(t), bool), signal)
        for h in range(4):
            hours.append({"participant_id": pid, "hour_index": h})
            labels.append({"state_now": states[h]})
    data = Dataset(SPEC, pd.DataFrame(hours), pd.DataFrame(labels), windows=windows)
    return WindowLogistic(["state"], ["now"], params={"baseline": {"mode": baseline}}, spec=SPEC).fit(data, seed=seed)


def publish(settings, version, model, harnet="fake-weights"):
    """A release in the registry as steps/register.py lays one out (manifest, model/, stats.json)."""
    folder = loader.Path(settings.registry) / FAMILY / f"v{version}"
    model.save(folder / "model")
    manifest = {"family": FAMILY, "candidate": model.family, "model_sha256": folder_sha256(folder / "model"),
                "harnet10_sha256": harnet, "version": version, "model_id": f"{FAMILY}-v{version}"}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "stats.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    return folder


def activate(settings, version):
    (loader.Path(settings.registry) / FAMILY / "active.json").write_text(json.dumps({"version": version}))


def counting(calls):
    def load(*args, **kwargs):
        calls.append(args[1])
        return loader.load_version(*args, **kwargs)
    return load


def test_the_active_version_is_fetched_checked_and_served(settings):
    publish(settings, 1, trained())
    activate(settings, 1)
    holder = ModelHolder(settings)
    assert not holder.ready
    assert holder.refresh() is True
    served = holder.get()
    assert (served.version, served.model_id, served.candidate) == (1, f"{FAMILY}-v1", "window_logistic")
    assert served.needs == ("windows",) and served.labels == ("state_now",) and served.stats == {"version": 1}
    assert (settings.cache_dir / "bundles" / FAMILY / "v1" / "model" / "manifest.json").is_file()
    status = holder.status()
    assert status["ready"] and status["version"] == 1 and status["previous_version"] is None
    assert status["last_error"] is None and status["last_check"]
    assert holder.refresh() is False                  # nothing changed: nothing reloaded


def test_a_release_swaps_in_and_a_rollback_to_the_one_before_is_instant(settings):
    calls = []
    holder = ModelHolder(settings, loader=counting(calls))
    publish(settings, 1, trained(seed=0))
    activate(settings, 1)
    holder.refresh()
    publish(settings, 2, trained(seed=1))
    activate(settings, 2)
    assert holder.refresh() is True
    assert holder.get().version == 2 and holder.status()["previous_version"] == 1
    activate(settings, 1)                             # register.py rollback
    assert holder.refresh() is True
    assert holder.get().version == 1 and holder.status()["previous_version"] == 2
    assert calls == [1, 2]                            # the rollback loaded nothing


def test_a_bundle_changed_since_export_is_refused_and_the_old_version_kept(settings):
    calls = []
    holder = ModelHolder(settings, loader=counting(calls))
    publish(settings, 1, trained())
    activate(settings, 1)
    holder.refresh()
    folder = publish(settings, 2, trained(seed=1))
    with open(folder / "model" / "weights" / "classifiers.joblib", "ab") as f:
        f.write(b"tampered")
    activate(settings, 2)
    assert holder.refresh() is False
    assert holder.get().version == 1
    assert "SHA-256" in holder.status()["last_error"]
    assert not (settings.cache_dir / "bundles" / FAMILY / "v2").exists()   # the bad copy isn't kept
    holder.refresh()
    assert calls == [1, 2]                            # not tried again on every check


def test_a_model_trained_with_other_harnet10_weights_is_refused(settings):
    publish(settings, 1, trained(), harnet="other-weights")
    activate(settings, 1)
    holder = ModelHolder(settings)
    assert holder.refresh() is False
    with pytest.raises(NotReady, match="harnet10"):
        holder.get()


def test_a_model_needing_inputs_the_engine_cant_build_is_refused(settings):
    publish(settings, 1, trained())
    activate(settings, 1)
    holder = ModelHolder(settings, supported=())
    assert holder.refresh() is False
    assert "can't build" in holder.status()["last_error"]


def test_with_no_active_version_the_engine_isnt_ready(settings):
    holder = ModelHolder(settings)
    assert holder.refresh() is False
    with pytest.raises(NotReady, match="no active version"):
        holder.get()
    assert holder.status()["ready"] is False


def test_the_watcher_picks_up_a_release_in_the_background(settings):
    from dataclasses import replace
    publish(settings, 1, trained())
    activate(settings, 1)
    holder = ModelHolder(replace(settings, refresh_seconds=0.05))
    holder.start()
    try:
        assert holder.get().version == 1
        publish(settings, 2, trained(seed=1))
        activate(settings, 2)
        deadline = time.monotonic() + 30
        while holder.get().version != 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert holder.get().version == 2
    finally:
        holder.stop()


def test_the_self_test_refuses_probabilities_that_arent():
    model = trained()
    self_test(model)                                  # a real one passes
    broken = SimpleNamespace(family="broken", needs=("windows",), spec=SPEC, labels=("state_now",),
                             predict=lambda data: SimpleNamespace(probs={"state_now": np.full((1, 7), np.nan)}))
    with pytest.raises(BundleError, match="probability"):
        self_test(broken)


def test_settings_come_from_the_environment_and_bad_ones_stop_the_start():
    s = Settings.from_env({"MODEL_REGISTRY": "gs://team17-mlops-neu-models/"})
    assert (s.family, s.refresh_seconds, s.harnet_source) == (FAMILY, 60, None)
    assert s.family_dir == "gs://team17-mlops-neu-models/parkinsons-risk"
    s = Settings.from_env({"MODEL_REGISTRY": "/r", "ENGINE_MODEL_FAMILY": "other", "ENGINE_REFRESH_SECONDS": "15",
                           "ENGINE_HARNET_SOURCE": "gs://b/harnet10", "ENGINE_CACHE_DIR": "/c"})
    assert (s.family, s.refresh_seconds, s.harnet_source, str(s.cache_dir).replace("\\", "/")) == \
        ("other", 15, "gs://b/harnet10", "/c")
    for env, match in (({}, "MODEL_REGISTRY"),
                       ({"MODEL_REGISTRY": "/r", "ENGINE_REFRESH_SECONDS": "1"}, "ENGINE_REFRESH_SECONDS"),
                       ({"MODEL_REGISTRY": "/r", "ENGINE_REFRESH_SECONDS": "soon"}, "ENGINE_REFRESH_SECONDS"),
                       ({"MODEL_REGISTRY": "/r", "ENGINE_MODEL_FAMILY": "a/b"}, "ENGINE_MODEL_FAMILY")):
        with pytest.raises(ConfigError, match=match):
            Settings.from_env(env)
