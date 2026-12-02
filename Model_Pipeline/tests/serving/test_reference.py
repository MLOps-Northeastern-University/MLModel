"""reference.json: the numbers a model gave at export, which the engine checks it still gives before serving it."""

import json

import numpy as np
import pytest

from model_pipeline.steps import reference
from model_pipeline.steps.export import write_bundle
from model_pipeline.steps.reference import ReferenceMismatch, check, record, reference_input
from serving.loader import BundleError, ModelHolder, load_version, self_test
from serving.settings import Settings
from tests.serving.helpers import FAMILY, SPEC, activate, publish, trained


@pytest.fixture
def settings(tmp_path):
    return Settings(registry=str(tmp_path / "registry"), family=FAMILY, harnet_source=None,
                    cache_dir=tmp_path / "cache", refresh_seconds=60)


def test_the_input_is_the_same_every_time_and_made_up():
    a, b = reference_input(SPEC), reference_input(SPEC)
    wa, wb = a.windows[reference.PARTICIPANT_ID], b.windows[reference.PARTICIPANT_ID]
    assert np.array_equal(wa.signal, wb.signal) and wa.signal.shape == (30, 3, SPEC.samples)
    assert list(a.hours[reference.PARTICIPANT]) == [reference.PARTICIPANT_ID]


def test_a_model_matches_its_own_reference_and_the_record_says_what_it_was_made_from():
    model = trained(targets=("state", "sleep"))
    ref = record(model)
    assert ref["input"]["spec_version"] == SPEC.version and ref["atol"] == reference.DEFAULT_ATOL
    assert set(ref["outputs"]) == {"state_now", "sleep_now"}
    assert np.allclose(np.sum(ref["outputs"]["state_now"], axis=1), 1.0)
    check(model, json.loads(json.dumps(ref)))                       # through JSON, as it's stored


def moved(ref, by):
    """The reference with its first probability moved: what a model with other weights would give."""
    out = json.loads(json.dumps(ref))
    row = out["outputs"]["state_now"][0]
    row[0], row[1] = row[0] + by, row[1] - by
    return out


def test_numbers_moved_beyond_atol_are_a_mismatch_and_within_it_arent():
    model = trained()
    ref = record(model)
    check(model, moved(ref, reference.DEFAULT_ATOL / 2))             # a GPU-to-CPU difference passes
    with pytest.raises(ReferenceMismatch, match="differs by 0.01"):
        check(model, moved(ref, 0.01))


@pytest.mark.parametrize("change, message", [
    (lambda r: r["outputs"].pop("state_now"), "labels"),
    (lambda r: r["outputs"].update(state_now=[[0.5, 0.5]]), "shape"),
    (lambda r: r["input"].update(spec_version=99), "window spec"),
])
def test_a_reference_that_doesnt_fit_the_model_is_a_mismatch(change, message):
    model = trained()
    ref = record(model)
    change(ref)
    with pytest.raises(ReferenceMismatch, match=message):
        check(model, ref)


def test_a_model_the_engine_cant_serve_gets_no_reference():
    class Hourly:
        needs = ("features",)
    assert record(Hourly()) is None


def test_the_engine_self_test_scores_the_reference_input():
    # One input for both, so a self-test pass and the reference check are about the same numbers.
    model = trained()
    self_test(model)
    assert np.allclose(model.predict(reference_input(model.spec)).probs["state_now"],
                       record(model)["outputs"]["state_now"])


def test_the_bundle_holds_the_reference(tmp_path):
    model_dir = tmp_path / "saved"
    trained().save(model_dir)
    bundle = write_bundle(tmp_path / "bundle", model_dir, {"family": FAMILY}, {}, reference_cases={"atol": 1e-3})
    assert json.loads((bundle / "reference.json").read_text()) == {"atol": 1e-3}
    assert not (write_bundle(tmp_path / "bundle2", model_dir, {"family": FAMILY}, {}) / "reference.json").exists()


def release_with_reference(settings, version, model, ref):
    folder = publish(settings.registry, version, model)
    (folder / reference.FILE).write_text(json.dumps(ref), encoding="utf-8")
    return folder


def test_the_engine_serves_a_release_that_gives_its_reference_numbers(settings):
    model = trained()
    release_with_reference(settings, 1, model, record(model))
    activate(settings.registry, 1)
    holder = ModelHolder(settings)
    assert holder.refresh() and holder.get().version == 1


def test_the_engine_refuses_a_release_that_doesnt_and_keeps_the_old_one(settings):
    good = trained(seed=0)
    release_with_reference(settings, 1, good, record(good))
    activate(settings.registry, 1)
    holder = ModelHolder(settings)
    holder.refresh()
    # v2 gives other numbers than its reference (other weights, other harnet10, other code).
    other = trained(seed=1)
    release_with_reference(settings, 2, other, moved(record(other), 0.05))
    activate(settings.registry, 2)
    assert holder.refresh() is False
    assert holder.get().version == 1
    assert holder.status()["last_error"].startswith("v2 can't be served: v2 doesn't give the numbers")
    with pytest.raises(BundleError, match="doesn't give the numbers"):
        load_version(settings, 2)
