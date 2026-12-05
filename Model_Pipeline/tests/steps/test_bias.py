"""The bias step: slices, the gate, reweighing, and a run from train's real outputs to the report."""

import json

import numpy as np
import pandas as pd
import pytest

from model_pipeline.core.errors import ConfigError, GateError, SchemaError
from model_pipeline.models import registry
from model_pipeline.steps import bias
from model_pipeline.steps.bias import (CheckBias, check_gaps, group_scores, reweighing_weights, settings,
                                       slice_values)
from model_pipeline.steps.train import TrainModels
from model_pipeline.tracking.memory_tracker import MemoryTracker
from tests.steps.fake_models import SPLIT, biased_dataset, pipeline_config


# The data draws whose gaps are the kind's alone. With 10 development patients a group's OFF recall is
# noisy, and some draws also give a chance gap just over 0.10 in another column (sex, or age group after
# reweighing), which these tests aren't about.
IMBALANCE_SEED, SIGNAL_SEED = 3, 0


@pytest.fixture(autouse=True)
def fake_family(monkeypatch):
    monkeypatch.setitem(registry.FAMILIES, "fake_hourly", "tests.steps.fake_models:HourlyLogistic")


@pytest.fixture
def alerts(monkeypatch):
    sent = []
    monkeypatch.setattr(bias, "notify", lambda subject, body, cfg=None: sent.append((subject, body)))
    return sent


def trained(tmp_path, kind="signal", seed=0, **bias_settings):
    """Train the fake family on biased data, as the pipeline does; return (cfg, data, candidates)."""
    cfg = pipeline_config(tmp_path, **bias_settings)
    data = biased_dataset(kind=kind, seed=seed)
    candidates = TrainModels(cfg, MemoryTracker()).run(data, SPLIT)
    return cfg, data, candidates


# ---- settings and slices ------------------------------------------------------------------------

def test_a_check_without_its_own_gap_uses_max_recall_gap(tmp_path):
    opts = settings(pipeline_config(tmp_path))
    assert opts["checks"][0]["max_gap"] == 0.10 and opts["checks"][1]["max_gap"] == 0.5
    assert opts["predictions"] == "cv" and opts["min_participants"] == 2


@pytest.mark.parametrize("change, message", [
    ({"checks": []}, "at least one"),
    ({"checks": [{"label": "state_later", "metric": "off_auc"}]}, "unknown label"),
    ({"predictions": "train"}, "cv or test"),
    ({"threshold": 1.5}, "threshold"),
    ({"judge_columns": ["visit"]}, "judge_columns"),
    ({"noise_test": {"permutations": 2000, "level": 0.05}}, "noise_test"),
])
def test_bad_settings_are_refused(tmp_path, change, message):
    with pytest.raises(ConfigError, match=message):
        settings(pipeline_config(tmp_path, **change))


def test_slices_come_from_the_hours_or_else_the_patients_table():
    data = biased_dataset(hours=3)
    slices = slice_values(data, ["sex", "dbs"])
    assert len(slices) == len(data.hours) and list(slices.columns[:2]) == ["participant_id", "hour_index"]
    assert set(slices["sex"]) == {"female", "male"}
    assert set(slices["dbs"]) == {"yes", "no"}                  # booleans, from the patients table
    with pytest.raises(SchemaError, match="pd_subtype"):
        slice_values(data, ["pd_subtype"])


def test_a_missing_slice_value_becomes_its_own_unknown_group():
    data = biased_dataset(hours=3)
    data.hours.loc[data.hours["participant_id"] == "P01", "sex"] = None
    assert slice_values(data, ["sex"]).loc[lambda s: s.participant_id == "P01", "sex"].eq("unknown").all()


# ---- scores and the gate ------------------------------------------------------------------------

def frame(y, p_off, people):
    """A state_now predictions frame: P(off) on the off class, the rest on on."""
    from model_pipeline.core.targets import STATE_CLASSES
    out = pd.DataFrame({"participant_id": people, "y_true": y})
    for c in STATE_CLASSES:
        out[c] = 0.0
    out["off"] = p_off
    out["on"] = 1 - np.asarray(p_off)
    return out


def test_question_rates_count_p_yes_at_the_threshold():
    # Two OFF hours (class 0) and two ON hours (1); P(off) 0.9, 0.4, 0.6, 0.1.
    f = frame([0.0, 0.0, 1.0, 1.0], [0.9, 0.4, 0.6, 0.1], ["A", "A", "B", "B"])
    scores = group_scores("state_now", f, threshold=0.5)
    assert scores["off_recall"] == 0.5 and scores["off_precision"] == 0.5 and scores["off_fpr"] == 0.5
    assert scores["off_auc"] == 0.75                              # from core/metrics, the shared score


def groups(**values):
    """slice_scores-shaped groups: name=(metric value, hours, patients)."""
    return {g: {"hours": h, "participants": p, "metrics": {"off_recall": v}} for g, (v, h, p) in values.items()}


def opts(**kw):
    return {"min_rows": 20, "min_participants": 2, **kw}


def test_the_gap_is_between_the_best_and_worst_judged_group():
    slices = {"state_now": {"sex": groups(female=(0.9, 100, 5), male=(0.6, 100, 5))}}
    check = [{"label": "state_now", "metric": "off_recall", "max_gap": 0.1}]
    [r] = check_gaps(slices, check, ["sex"], opts())
    assert r["status"] == "fail" and r["gap"] == pytest.approx(0.3)
    assert (r["worst_group"], r["best_group"]) == ("male", "female")


def test_groups_with_too_few_patients_or_hours_are_not_judged():
    slices = {"state_now": {"sex": groups(female=(0.9, 100, 5), male=(0.2, 100, 1), other=(0.1, 5, 3),
                                          unknown=(0.0, 100, 9))}}
    check = [{"label": "state_now", "metric": "off_recall", "max_gap": 0.1}]
    [r] = check_gaps(slices, check, ["sex"], opts())
    assert r["status"] == "not_judged" and r["judged_groups"] == ["female"]
    assert set(r["skipped_groups"]) == {"male", "other", "unknown"}


# ---- the chance test: is a gap bigger than which patients happen to be in a group? ----------------

NOISE = {"permutations": 2000, "alpha": 0.05, "seed": 0}


def per_patient_case(a_values, b_values, mixed=()):
    """Two groups' per-patient AUCs as check_gaps gets them: the slice scores and the patients."""
    values = {f"a{i}": v for i, v in enumerate(a_values)} | {f"b{i}": v for i, v in enumerate(b_values)}
    people = {p: (None if p in mixed else p[0]) for p in values}
    slices = {"state_now": {"dbs": {
        g: {"hours": 100, "participants": len(vs), "metrics": {"off_auc_per_patient": float(np.mean(vs))}}
        for g, vs in (("a", a_values), ("b", b_values))}}}
    patients = {"state_now": {"off_auc_per_patient": {"dbs": {"values": values, "groups": people}}}}
    check = [{"label": "state_now", "metric": "off_auc_per_patient", "max_gap": 0.10}]
    return slices, check, patients


def test_a_gap_a_few_patients_explain_passes_the_chance_test():
    # 4 patients a group, each patient's own AUC all over the place: a 0.2 gap is easily chance.
    slices, check, patients = per_patient_case([0.9, 0.5, 0.75, 0.55], [0.35, 0.8, 0.45, 0.5])
    [r] = check_gaps(slices, check, ["dbs"], opts(noise_test=NOISE), patients)
    assert r["gap"] == pytest.approx(0.15) and r["p_value"] > 0.05 and r["status"] == "pass"
    assert r["chance_gap_95"] > r["gap"]


def test_a_gap_every_patient_shows_fails_the_chance_test():
    rng = np.random.default_rng(0)
    slices, check, patients = per_patient_case(list(0.8 + rng.normal(0, 0.03, 12)),
                                               list(0.55 + rng.normal(0, 0.03, 12)))
    [r] = check_gaps(slices, check, ["dbs"], opts(noise_test=NOISE), patients)
    assert r["gap"] > 0.2 and r["p_value"] < 0.01 and r["status"] == "fail"


def test_a_real_but_small_gap_still_passes_under_max_gap():
    slices, check, patients = per_patient_case([0.70] * 12, [0.64] * 12)
    [r] = check_gaps(slices, check, ["dbs"], opts(noise_test=NOISE), patients)
    assert r["p_value"] < 0.01 and r["status"] == "pass"           # real, but under 0.10


def test_a_column_whose_patients_span_groups_isnt_judged():
    slices, check, patients = per_patient_case([0.9] * 6, [0.5] * 6, mixed={"a0"})
    [r] = check_gaps(slices, check, ["dbs"], opts(noise_test=NOISE), patients)
    assert r["status"] == "not_judged" and "more than one group" in r["reason"]


def test_without_the_noise_test_the_gap_alone_decides():
    slices, check, patients = per_patient_case([0.9, 0.5, 0.75, 0.55], [0.35, 0.8, 0.45, 0.5])
    [r] = check_gaps(slices, check, ["dbs"], opts(), patients)
    assert r["status"] == "fail" and "p_value" not in r


def test_each_patients_own_auc_averaged_over_seeds():
    frame = pd.DataFrame({
        "participant_id": ["p1"] * 4 + ["p2"] * 4 + ["p3"] * 2, "seed": [0] * 10,
        "y_true": [0, 0, 1, 1, 0, 1, 0, 1, 1, 1],                    # p3 has no OFF hour: left out
        "off": [0.9, 0.8, 0.2, 0.1, 0.4, 0.6, 0.6, 0.4, 0.3, 0.2],
        "on": [0.1, 0.2, 0.8, 0.9, 0.6, 0.4, 0.4, 0.6, 0.7, 0.8], "dyskinetic": [0.0] * 10})
    values = bias.patient_values(frame, "state_now", "off_auc_per_patient")
    assert values == {"p1": pytest.approx(1.0), "p2": pytest.approx(0.5)}


def test_each_patients_own_balanced_accuracy():
    frame = pd.DataFrame({
        "participant_id": ["p1"] * 4 + ["p2"] * 2, "seed": [0] * 6,
        "y_true": [0, 1, 2, 2, 1, 1],                                 # p2 has one answer only: left out
        "off": [0.8, 0.1, 0.1, 0.6, 0.2, 0.2], "on": [0.1, 0.8, 0.1, 0.2, 0.7, 0.7],
        "dyskinetic": [0.1, 0.1, 0.8, 0.2, 0.1, 0.1]})
    values = bias.patient_values(frame, "state_now", "balanced_accuracy_per_patient")
    assert values == {"p1": pytest.approx((1 + 1 + 0.5) / 3)}


def test_a_group_with_too_few_patients_who_have_the_score_isnt_judged():
    # 6 patients a group, but only one in group a has the score (say, the only one with dyskinetic hours).
    slices, check, patients = per_patient_case([0.9], [0.5, 0.55, 0.6, 0.5, 0.45])
    for g in slices["state_now"]["dbs"].values():
        g["participants"] = 6
    [r] = check_gaps(slices, check, ["dbs"], opts(noise_test=NOISE, min_participants=5), patients)
    assert r["status"] == "not_judged" and "who have this score" in r["reason"]


def test_only_the_judge_columns_are_judged_the_rest_are_reported(tmp_path, alerts):
    cfg, data, candidates = trained(tmp_path, kind="imbalance", seed=IMBALANCE_SEED,
                                    judge_columns=["sex", "age_group"], max_recall_gap=1.0)
    CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    report = json.loads((tmp_path / "bias" / "bias.json").read_text(encoding="utf-8"))
    result = report["candidates"]["fake_hourly"]
    assert {c["column"] for c in result["checks"]} == {"sex", "age_group"}
    assert "dbs" in result["slices"]["state_now"]                  # still in the report


def test_a_check_naming_a_score_the_label_lacks_is_an_error():
    slices = {"state_now": {"sex": groups(female=(0.9, 100, 5), male=(0.6, 100, 5))}}
    with pytest.raises(ConfigError, match="no score 'asleep_auc'"):
        check_gaps(slices, [{"label": "state_now", "metric": "asleep_auc", "max_gap": 0.1}], ["sex"], opts())


# ---- reweighing ---------------------------------------------------------------------------------

def test_reweighing_makes_group_and_answer_independent():
    rng = np.random.default_rng(1)
    group = np.where(rng.random(400) < 0.3, "male", "female")
    # OFF is rarer among men: 20% against 50%.
    off = np.where(group == "male", rng.random(400) < 0.2, rng.random(400) < 0.5)
    labels = pd.DataFrame({"state_now": np.where(off, 0.0, 1.0)})   # OFF or ON
    slices = pd.DataFrame({"sex": group})
    w = reweighing_weights(labels, slices, [{"label": "state_now", "metric": "off_recall", "column": "sex"}],
                           max_weight=100)
    weighted_off = {g: w[(group == g) & off].sum() / w[group == g].sum() for g in ("male", "female")}
    assert weighted_off["male"] == pytest.approx(weighted_off["female"]) == pytest.approx(off.mean())


def test_unanswered_hours_keep_weight_1_and_weights_are_capped():
    labels = pd.DataFrame({"state_now": [0.0, 1.0, 1.0, 1.0, np.nan]})
    slices = pd.DataFrame({"sex": ["male", "female", "female", "female", "male"]})
    failure = [{"label": "state_now", "metric": "off_recall", "column": "sex"}]
    w = reweighing_weights(labels, slices, failure, max_weight=2.0)
    assert w[4] == 1.0 and w.max() <= 2.0 and w.min() >= 0.5
    assert np.all(reweighing_weights(labels, slices, failure, power=0) == 1.0)


# ---- the step, from train's outputs ---------------------------------------------------------------

def test_a_gap_from_imbalance_fails_the_gate_alerts_and_reweighing_fixes_it(tmp_path, alerts):
    # OFF is rare in DBS patients and the model reads DBS, so it misses their OFF hours.
    cfg, data, candidates = trained(tmp_path, kind="imbalance", seed=IMBALANCE_SEED)
    tracker = MemoryTracker()
    out = CheckBias(cfg, tracker).run(candidates, data=data, split=SPLIT)

    original, mitigated = out
    assert original["name"] == "fake_hourly" and original["gates"]["bias"] is False
    assert any("by dbs" in f for f in original["bias"]["failed"])
    assert mitigated["name"] == "fake_hourly_reweighted" and mitigated["mitigated_from"] == "fake_hourly"
    assert mitigated["gates"]["bias"] is True
    assert registry.load(mitigated["model_dir"]).manifest()["training"]["weighted"] is True
    assert "cv/state_now/off_auc" in mitigated["metrics"]
    assert alerts and "Bias gate failed" in alerts[0][0] and "dbs" in alerts[0][1]

    folder = tmp_path / "bias"
    report = json.loads((folder / "bias.json").read_text(encoding="utf-8"))
    by_dbs = report["candidates"]["fake_hourly"]["slices"]["state_now"]["dbs"]
    assert by_dbs["no"]["metrics"]["off_recall"] > by_dbs["yes"]["metrics"]["off_recall"]
    assert by_dbs["yes"]["participants"] == 4 and by_dbs["no"]["participants"] == 6
    [gap] = report["mitigation"]["fake_hourly"]["gaps"]
    assert gap["check"] == "state_now/off_recall by dbs" and gap["after"] < 0.1 < gap["before"] and gap["fixed"]
    assert "cv/state_now/off_auc" in report["mitigation"]["fake_hourly"]["selection_metric"]
    text = (folder / "bias_report.md").read_text(encoding="utf-8")
    assert "# Bias report" in text and "Trade-off" in text and "**fail**" in text
    assert (folder / "plots" / "fake_hourly__state_now__off_recall.png").stat().st_size > 0
    saved = json.loads((tmp_path / "candidates.json").read_text(encoding="utf-8"))   # the shared file
    assert [c["name"] for c in saved] == ["fake_hourly", "fake_hourly_reweighted"]
    assert [c["gates_passed"] for c in saved] == [False, True]                       # what select reads
    assert not (folder / "candidates.json").exists()

    run = tracker.find("bias")
    assert run.tags["owner"] == "P3"
    names = [r.name for r in tracker.children(run.run_id)]
    assert names[:2] == ["bias-fake_hourly", "fake_hourly_reweighted"]
    logged = tracker.find("bias-fake_hourly").latest("cv/state_now/bias_gap_off_recall_dbs")
    assert logged == pytest.approx(gap["before"])


def test_reweighing_cant_fix_a_gap_from_weaker_signal_so_the_release_is_blocked(tmp_path, alerts):
    # OFF is as common in men as in women, but their movement shows it less: nothing to rebalance.
    cfg, data, candidates = trained(tmp_path, kind="signal", seed=SIGNAL_SEED)
    with pytest.raises(GateError, match="even after mitigation"):
        CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    report = json.loads((tmp_path / "bias" / "bias.json").read_text(encoding="utf-8"))
    [gap] = report["mitigation"]["fake_hourly"]["gaps"]
    assert gap["check"] == "state_now/off_recall by sex" and not gap["fixed"]
    assert abs(gap["after"] - gap["before"]) < 0.05
    assert "still fails" in (tmp_path / "bias" / "bias_report.md").read_text(encoding="utf-8")


def test_mitigation_weights_come_from_each_folds_training_patients_only(tmp_path, alerts, monkeypatch):
    cfg, data, candidates = trained(tmp_path, kind="imbalance", seed=IMBALANCE_SEED)
    seen = []
    real = bias.reweighing_weights
    monkeypatch.setattr(bias, "reweighing_weights", lambda labels, slices, *a, **k: (
        seen.append(set(slices["participant_id"])), real(labels, slices, *a, **k))[1])
    CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    folds = [set(f) for f in SPLIT.folds]
    for k, people in enumerate(seen[:len(folds)]):
        assert people == set(SPLIT.development) - folds[k]          # never the fold's validation patients
    assert seen[-1] == set(SPLIT.development)                       # the final refit: every development patient
    assert not any(set(SPLIT.test) & s for s in seen)


def test_a_fair_enough_model_passes_without_mitigation(tmp_path, alerts):
    cfg, data, candidates = trained(tmp_path, max_recall_gap=1.0)
    out = CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    assert [c["name"] for c in out] == ["fake_hourly"] and out[0]["gates"]["bias"] is True
    assert alerts == []
    assert "No candidate needed mitigation" in (tmp_path / "bias" / "bias_report.md").read_text(encoding="utf-8")


def test_no_candidate_passing_blocks_the_release(tmp_path, alerts):
    cfg, data, candidates = trained(tmp_path, mitigation={"enabled": False})
    with pytest.raises(GateError, match="bias gate failed"):
        CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    assert (tmp_path / "bias" / "bias.json").exists() and alerts       # reported and alerted before failing


def test_other_gates_on_a_candidate_are_kept(tmp_path, alerts):
    cfg, data, candidates = trained(tmp_path, max_recall_gap=1.0)
    candidates[0]["gates"] = {"validation": True}
    out = CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    assert out[0]["gates"] == {"validation": True, "bias": True} and out[0]["gates_passed"] is True


def test_gates_passed_needs_every_gate_so_a_failed_validation_still_blocks(tmp_path, alerts):
    cfg, data, candidates = trained(tmp_path, max_recall_gap=1.0)
    candidates[0]["gates"] = {"validation": False}
    out = CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)   # bias itself passes
    assert out[0]["gates"] == {"validation": False, "bias": True} and out[0]["gates_passed"] is False


def test_a_validation_failure_set_by_evaluate_is_never_overwritten(tmp_path, alerts):
    cfg, data, candidates = trained(tmp_path, max_recall_gap=1.0)
    candidates[0]["gates_passed"] = False                           # how evaluate (P1) reports a failure
    out = CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    assert out[0]["gates"] == {"validation": False, "bias": True} and out[0]["gates_passed"] is False


def test_the_reweighted_candidate_is_held_to_the_validation_gate(tmp_path, alerts):
    cfg, data, candidates = trained(tmp_path, kind="imbalance", seed=IMBALANCE_SEED)
    cfg["validation_gate"] = {"min": {"cv/state_now/off_auc": 0.99}}  # higher than any model here
    CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)    # bias passes; select blocks it
    saved = json.loads((tmp_path / "candidates.json").read_text(encoding="utf-8"))
    mitigated = saved[1]
    assert mitigated["gates"] == {"validation": False, "bias": True} and mitigated["gates_passed"] is False
    assert "cv/state_now/off_auc" in mitigated["validation_failures"][0]


def test_a_gate_that_judged_nothing_blocks_and_isnt_mitigated(tmp_path, alerts):
    # Every group needs 7 patients; none has that many, so no check can be judged.
    cfg, data, candidates = trained(tmp_path, max_recall_gap=1.0, min_slice_participants=7)
    with pytest.raises(GateError, match="no candidate passed"):
        CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    saved = json.loads((tmp_path / "candidates.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in saved] == ["fake_hourly"]            # no pointless reweighted retrain
    assert saved[0]["gates"]["bias"] is False and saved[0]["bias"]["judged"] == 0
    assert any("nothing could be judged" in body for _, body in alerts)
    assert "fail** (nothing judged)" in (tmp_path / "bias" / "bias_report.md").read_text(encoding="utf-8")


def test_missing_predictions_say_to_run_train(tmp_path):
    cfg = pipeline_config(tmp_path)
    with pytest.raises(SchemaError, match="run train first"):
        CheckBias(cfg, MemoryTracker()).run([{"name": "x"}], data=biased_dataset(hours=3), split=SPLIT)


def test_the_reweighted_candidate_is_built_with_the_tuned_settings(tmp_path, alerts):
    # Train trains with tune's settings (train.use_tuned), so the reweighted copy must too: it should
    # differ from the candidate it replaces only in its training weights.
    from model_pipeline.experiments import candidate_fingerprint, write_tuned
    cfg, data, candidates = trained(tmp_path, kind="imbalance", seed=IMBALANCE_SEED)
    [(name, template)] = registry.candidates(cfg)
    write_tuned(tmp_path, {name: {"params": {"C": 0.5}, "candidate_hash": candidate_fingerprint(template),
                                  "split_hash": SPLIT.hash, "data_hash": "tuned-on"}})
    cfg["train"]["use_tuned"] = True
    _, mitigated = CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    assert registry.load(mitigated["model_dir"]).params["C"] == 0.5
    # Without use_tuned it keeps its config's setting.
    cfg["train"]["use_tuned"] = False
    _, mitigated = CheckBias(cfg, MemoryTracker()).run(candidates, data=data, split=SPLIT)
    assert registry.load(mitigated["model_dir"]).params["C"] == 1.0
