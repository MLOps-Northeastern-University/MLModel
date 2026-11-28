import pytest

from model_pipeline.models.motor_causal_transformer import harnet as harnet_module
from serving.windows import data_config
from tests.serving.helpers import Fake


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch):
    """CPU, the fake harnet10 ("fake-weights"), and the variables the engine sets restored afterwards."""
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    monkeypatch.setenv("MODEL_FEATURE_CACHE", str(tmp_path / "features"))
    monkeypatch.delenv("MODEL_HARNET_HUB", raising=False)
    monkeypatch.setattr(harnet_module.Harnet10, "load",
                        classmethod(lambda cls, hub, device="cpu", batch_size=2048: cls(Fake(), "fake-weights")))
    data_config.cache_clear()
