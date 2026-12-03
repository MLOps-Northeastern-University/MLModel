"""What the engine's tests share: a stand-in harnet10, a small trained model, a release in a registry folder."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from model_pipeline.core.data import Dataset, Windows, WindowSpec
from model_pipeline.models.window_classifier import WindowLogistic
from model_pipeline.steps.export import folder_sha256

SPEC = WindowSpec(version=1, seconds=10, rate_hz=30, axes=3)
FAMILY = "parkinsons-risk"
H = 3600


class Fake(nn.Module):
    """Stands in for harnet10: the window's mean per axis, spread over 1,024 features."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Linear(3, 1024)

    def forward(self, x):
        return self.proj(x.mean(-1)).unsqueeze(-1)


def trained(seed=0, baseline=None, targets=("state",)):
    """A small window_logistic, fitted on made-up windows whose movement follows the state (OFF or good)."""
    rng = np.random.default_rng(seed)
    windows, hours, labels = {}, [], []
    for pid in ("A", "B"):
        t = np.arange(0, 8 * H, 120.0)
        states = np.tile([0.0, 1.0], 4)   # OFF and ON
        signal = rng.normal(size=(len(t), 3, 300)).astype(np.float32) * 0.1
        signal += states[(t // H).astype(int)][:, None, None] * 0.6   # ON hours move 0.6 more than OFF
        windows[pid] = Windows(t, np.ones(len(t), bool), signal)
        for h in range(8):
            hours.append({"participant_id": pid, "hour_index": h})
            labels.append({"state_now": states[h], "sleep_now": 0.0, "tremor_now": float(states[h] == 0)})
    data = Dataset(SPEC, pd.DataFrame(hours), pd.DataFrame(labels), windows=windows)
    params = {"baseline": baseline or {"mode": "none"}}
    return WindowLogistic(list(targets), ["now"], params=params, spec=SPEC).fit(data, seed=seed)


def publish(registry, version, model, harnet="fake-weights", family=FAMILY):
    """A release in the registry as steps/register.py lays one out (manifest, model/, stats.json)."""
    folder = Path(registry) / family / f"v{version}"
    model.save(folder / "model")
    manifest = {"family": family, "candidate": model.family, "model_sha256": folder_sha256(folder / "model"),
                "harnet10_sha256": harnet, "version": version, "model_id": f"{family}-v{version}"}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "stats.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    return folder


def activate(registry, version, family=FAMILY):
    (Path(registry) / family / "active.json").write_text(json.dumps({"version": version}))
