"""The bundle's reference.json: a fixed input, and the probabilities the model gave for it at export.

Owner: Ayush (P4)

The engine (serving/loader.py) scores the same input when it loads a version, and refuses the
version if its answers differ, so a release is served only when the server gives the numbers
training gave: the same weights, the same harnet10, the same code path. Before this, the engine's
self-test showed only that a model returns probabilities, not that they were the right ones.

The input is made up, never a patient's: an hour of 30 windows, every 2 minutes, of small noise
from a fixed seed, built by reference_input from the model's own window spec. Nothing in it can
identify anyone, so it can sit in the registry next to the model.

    reference.json
    {
      "input": {"kind": "synthetic_hour", "seed": 0, "windows": 30, "every_s": 120, "scale": 0.01,
                "spec_version": 1},
      "atol": 0.001,
      "outputs": {"state_now": [[...7 probabilities...]], "sleep_now": [[...]], ...}
    }

atol is how far a probability may move between the machine that exported it and the server.
1e-3 covers a model trained on a GPU and served on a CPU (float32 sums in another order), and is
still far below anything that would change a score the care portal shows (it rounds to 1e-2).

    record(model)              -> the reference, or None for a model the engine can't serve
    check(model, reference)    -> raises ReferenceMismatch when the outputs differ
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from model_pipeline.core.data import EVENT_COLUMNS, Dataset, Windows
from model_pipeline.core.errors import PipelineError
from model_pipeline.core.targets import HOUR_INDEX, PARTICIPANT

FILE = "reference.json"
# The made-up patient the reference (and the engine's self-test) scores. Never a real patient's id.
PARTICIPANT_ID = "engine-self-test"
# The inputs reference_input can build: only windows, as the engine (serving/loader.SUPPORTED_NEEDS).
NEEDS = ("windows", "events", "patients")
SEED, WINDOWS, EVERY_S, SCALE = 0, 30, 120.0, 0.01
DEFAULT_ATOL = 1e-3


class ReferenceMismatch(PipelineError):
    """The model's outputs on the reference input aren't the ones recorded at export."""


def reference_input(spec) -> Dataset:
    """The fixed input: one hour of WINDOWS made-up windows of the spec's shape, the same every time."""
    hours = pd.DataFrame({PARTICIPANT: [PARTICIPANT_ID], HOUR_INDEX: [0]})
    rng = np.random.default_rng(SEED)
    time_s = np.arange(0, WINDOWS * EVERY_S, EVERY_S)
    signal = (rng.normal(size=(len(time_s), spec.axes, spec.samples)) * SCALE).astype(np.float32)
    windows = {PARTICIPANT_ID: Windows(time_s, np.ones(len(time_s), bool), signal)}
    # No doses or check-ins, and a patient with the watch on the more affected side and no DBS: a model
    # that reads neither ignores them, so its outputs are as before.
    events = pd.DataFrame(columns=list(EVENT_COLUMNS))
    patients = pd.DataFrame({PARTICIPANT: [PARTICIPANT_ID], "more_affected_side": [True], "dbs": [False]})
    return Dataset(spec, hours, pd.DataFrame(index=hours.index), windows=windows, events=events, patients=patients)


def outputs(model) -> Dict[str, list]:
    """The model's probabilities on the reference input, per label: [[p per class]]."""
    out = model.predict(reference_input(model.spec))
    return {label: np.asarray(out.probs[label], dtype=float).tolist() for label in model.labels}


def record(model, atol: float = DEFAULT_ATOL) -> Optional[dict]:
    """The reference for this model, or None if it needs an input reference_input can't build.

    A model like that can't be served by the engine either (it refuses it at load), so there's
    nothing to check it against.
    """
    if set(model.needs) - set(NEEDS):
        return None
    spec = model.spec
    return {"input": {"kind": "synthetic_hour", "seed": SEED, "windows": WINDOWS, "every_s": EVERY_S,
                      "scale": SCALE, "spec_version": getattr(spec, "version", None)},
            "atol": atol, "outputs": outputs(model)}


def check(model, reference: dict) -> None:
    """Score the reference input and compare with what export recorded.

    Raises:
        ReferenceMismatch: A label is missing, has another shape, or a probability moved by more than atol.
    """
    spec_version = getattr(model.spec, "version", None)
    recorded_spec = (reference.get("input") or {}).get("spec_version")
    if recorded_spec is not None and spec_version != recorded_spec:
        raise ReferenceMismatch(f"the reference was recorded on window spec v{recorded_spec}, "
                                f"the model reads v{spec_version}")
    atol = float(reference.get("atol", DEFAULT_ATOL))
    expected = reference.get("outputs") or {}
    got = outputs(model)
    if set(got) != set(expected):
        raise ReferenceMismatch(f"labels {sorted(got)} on the reference input, {sorted(expected)} recorded")
    for label, want in expected.items():
        have, want = np.asarray(got[label], dtype=float), np.asarray(want, dtype=float)
        if have.shape != want.shape:
            raise ReferenceMismatch(f"{label}: shape {have.shape} on the reference input, {want.shape} recorded")
        worst = float(np.max(np.abs(have - want))) if have.size else 0.0
        if not np.isfinite(have).all() or worst > atol:
            raise ReferenceMismatch(f"{label}: a probability differs by {worst:.2g} from the one recorded at "
                                    f"export (allowed {atol:g})")
