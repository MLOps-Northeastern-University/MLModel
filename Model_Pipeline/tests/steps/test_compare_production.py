import pytest

from model_pipeline.core.errors import GateError
from model_pipeline.core.tracker import RunStatus
from model_pipeline.steps.compare_production import CompareProduction, failed_rules, passes
from model_pipeline.tracking.memory_tracker import MemoryTracker
from model_pipeline.utils.config import load_config


def test_must_improve_needs_a_higher_score():
    assert passes(0.72, 0.71, must_improve=True)
    assert not passes(0.71, 0.71, must_improve=True)


def test_hold_accepts_an_equal_score():
    assert passes(0.71, 0.71, must_improve=False)
    assert not passes(0.70, 0.71, must_improve=False)


RULES = [
    {"metric": "cv/state_now/off_auc", "must_improve": True},
    {"metric": "cv/tremor_now/auc", "must_improve": False},
]
PRODUCTION = {"cv/state_now/off_auc": 0.71, "cv/tremor_now/auc": 0.65}


def test_lists_every_failed_rule():
    new = {"cv/state_now/off_auc": 0.70, "cv/tremor_now/auc": 0.60}
    assert failed_rules(RULES, new, PRODUCTION) == [
        "cv/state_now/off_auc: 0.700 vs 0.710",
        "cv/tremor_now/auc: 0.600 vs 0.650",
    ]


def make_gate():
    tracker = MemoryTracker()
    gate = CompareProduction({"release_gate": {"rules": RULES}}, tracker)
    return gate, tracker


def test_a_better_model_passes():
    gate, tracker = make_gate()
    gate.run({"cv/state_now/off_auc": 0.74, "cv/tremor_now/auc": 0.65}, PRODUCTION)
    assert tracker.find("compare_production").tags["release_gate"] == "passed"


def test_a_worse_model_stops_the_run():
    gate, tracker = make_gate()
    with pytest.raises(GateError, match="cv/state_now/off_auc"):
        gate.run({"cv/state_now/off_auc": 0.70, "cv/tremor_now/auc": 0.65}, PRODUCTION)
    assert tracker.find("compare_production").tags["release_gate"] == "failed"


def test_the_first_model_goes_ahead():
    gate, tracker = make_gate()
    gate.run({"cv/state_now/off_auc": 0.50, "cv/tremor_now/auc": 0.50}, None)
    assert tracker.find("compare_production").tags["release_gate"] == "first_model"


def test_no_failures_when_every_rule_passes():
    new = {"cv/state_now/off_auc": 0.72, "cv/tremor_now/auc": 0.66}
    assert failed_rules(RULES, new, PRODUCTION) == []


def test_only_the_failed_rule_is_listed():
    new = {"cv/state_now/off_auc": 0.75, "cv/tremor_now/auc": 0.64}
    assert failed_rules(RULES, new, PRODUCTION) == ["cv/tremor_now/auc: 0.640 vs 0.650"]


def test_better_main_metric_with_others_held_passes():
    gate, tracker = make_gate()
    gate.run({"cv/state_now/off_auc": 0.72, "cv/tremor_now/auc": 0.65}, PRODUCTION)
    assert tracker.find("compare_production").tags["release_gate"] == "passed"


def test_a_tie_on_the_main_metric_fails():
    gate, _ = make_gate()
    with pytest.raises(GateError):
        gate.run({"cv/state_now/off_auc": 0.71, "cv/tremor_now/auc": 0.70}, PRODUCTION)


def test_a_failed_gate_marks_the_run_failed():
    gate, tracker = make_gate()
    with pytest.raises(GateError):
        gate.run({"cv/state_now/off_auc": 0.60, "cv/tremor_now/auc": 0.60}, PRODUCTION)
    assert tracker.find("compare_production").status == RunStatus.FAILED


def test_the_run_is_tagged_with_its_owner():
    gate, tracker = make_gate()
    gate.run({"cv/state_now/off_auc": 0.74, "cv/tremor_now/auc": 0.65}, PRODUCTION)
    assert tracker.find("compare_production").tags["owner"] == "P4"


def test_a_missing_metric_stops_the_run():
    gate, _ = make_gate()
    with pytest.raises(GateError, match="cv/tremor_now/auc"):
        gate.run({"cv/state_now/off_auc": 0.74}, PRODUCTION)


def test_reads_the_rules_from_the_real_config():
    # The rank score alone blocks; its parts and sleep are watched (2026-12-05).
    gate = CompareProduction(load_config(), MemoryTracker())
    assert gate.rules == [{"metric": "cv/overall/rank_score", "must_improve": True}]
    assert {w["metric"] for w in gate.watch} == {
        "cv/state_now/off_auc_per_patient", "cv/state_now/dyskinetic_auc_per_patient",
        "cv/state_now/balanced_accuracy", "cv/tremor_now/any_tremor_auc_per_patient",
        "cv/tremor_now/balanced_accuracy", "cv/sleep_now/asleep_auc_per_patient"}
    assert all(w["max_drop"] == 0.05 for w in gate.watch)


WATCH = [{"metric": "cv/state_now/off_auc_per_patient", "max_drop": 0.05},
         {"metric": "cv/tremor_now/any_tremor_auc_per_patient", "max_drop": 0.05}]
RANK_RULE = [{"metric": "cv/overall/rank_score", "must_improve": True}]


def watched_gate(monkeypatch):
    sent = []
    monkeypatch.setattr("model_pipeline.steps.compare_production.notify",
                        lambda subject, body, cfg=None: sent.append((subject, body)))
    tracker = MemoryTracker()
    gate = CompareProduction({"release_gate": {"rules": RANK_RULE, "watch": WATCH}}, tracker)
    return gate, tracker, sent


def test_a_better_rank_score_releases_even_with_one_part_much_worse_and_alerts(monkeypatch):
    gate, tracker, sent = watched_gate(monkeypatch)
    new = {"cv/overall/rank_score": 0.20, "cv/state_now/off_auc_per_patient": 0.70,
           "cv/tremor_now/any_tremor_auc_per_patient": 0.50}
    old = {"cv/overall/rank_score": 0.15, "cv/state_now/off_auc_per_patient": 0.62,
           "cv/tremor_now/any_tremor_auc_per_patient": 0.60}
    gate.run(new, old)                                              # no GateError: the rank score decides
    assert len(sent) == 1 and "drop" in sent[0][0]
    assert "any_tremor_auc_per_patient: 0.500 vs 0.600" in sent[0][1] and "off_auc" not in sent[0][1]
    assert "any_tremor" in tracker.find("compare_production").tags["release_gate_drops"]


def test_a_small_dip_is_neither_blocked_nor_alerted(monkeypatch):
    gate, _, sent = watched_gate(monkeypatch)
    gate.run({"cv/overall/rank_score": 0.2, "cv/state_now/off_auc_per_patient": 0.614},
             {"cv/overall/rank_score": 0.1, "cv/state_now/off_auc_per_patient": 0.638})
    assert sent == []


def test_v1s_within_names_stand_in_for_per_patient_scores(monkeypatch):
    # v1 has no rank score (skipped) and logged per-patient scores as _within.
    gate, _, sent = watched_gate(monkeypatch)
    gate.run({"cv/overall/rank_score": 0.11, "cv/state_now/off_auc_per_patient": 0.55},
             {"cv/state_now/off_auc_within": 0.638})
    assert len(sent) == 1 and "off_auc_per_patient: 0.550 vs 0.638" in sent[0][1]


def test_a_worse_rank_score_still_blocks_and_doesnt_alert_drops(monkeypatch):
    gate, _, sent = watched_gate(monkeypatch)
    with pytest.raises(GateError, match="rank_score"):
        gate.run({"cv/overall/rank_score": 0.1, "cv/state_now/off_auc_per_patient": 0.3},
                 {"cv/overall/rank_score": 0.2, "cv/state_now/off_auc_per_patient": 0.6})
    assert sent == []


def test_for_an_error_improving_means_going_down():
    rules = [{"metric": "cv/state_now/score_mae", "must_improve": True}]
    assert failed_rules(rules, {"cv/state_now/score_mae": 0.7}, {"cv/state_now/score_mae": 0.8}) == []
    assert failed_rules(rules, {"cv/state_now/score_mae": 0.9}, {"cv/state_now/score_mae": 0.8}) != []


def test_a_metric_missing_in_both_models_is_skipped():
    rules = RULES + [{"metric": "cv/state_now/dyskinetic_auc", "must_improve": False}]
    new = {"cv/state_now/off_auc": 0.74, "cv/tremor_now/auc": 0.65}
    assert failed_rules(rules, new, PRODUCTION) == []


def test_an_empty_nan_score_counts_as_missing():
    rules = [{"metric": "cv/state_now/dyskinetic_auc", "must_improve": False}]
    nan = float("nan")
    assert failed_rules(rules, {"cv/state_now/dyskinetic_auc": nan}, {"cv/state_now/dyskinetic_auc": nan}) == []
    assert failed_rules(rules, {"cv/state_now/dyskinetic_auc": nan}, {"cv/state_now/dyskinetic_auc": 0.6}) == [
        "cv/state_now/dyskinetic_auc: missing"]


def test_a_metric_the_active_model_lacks_is_skipped():
    rules = [{"metric": "cv/state_now/dyskinetic_auc", "must_improve": False}]
    assert failed_rules(rules, {"cv/state_now/dyskinetic_auc": 0.6}, {}) == []


def test_reruns_pass_when_dyskinetic_auc_is_missing_in_both():
    rules = RULES + [{"metric": "cv/state_now/dyskinetic_auc", "must_improve": True}]
    gate = CompareProduction({"release_gate": {"rules": rules}}, MemoryTracker())
    gate.run({"cv/state_now/off_auc": 0.74, "cv/tremor_now/auc": 0.65}, PRODUCTION)


def test_scores_from_another_patient_split_are_compared_but_flagged():
    gate, tracker = make_gate()
    gate.run({"cv/state_now/off_auc": 0.74, "cv/tremor_now/auc": 0.65}, PRODUCTION,
             new_split="aaaa", production_split="bbbb")
    tags = tracker.find("compare_production").tags
    assert tags["release_gate"] == "passed" and tags["release_gate_split"] == "differs"


def test_the_same_split_isnt_flagged():
    gate, tracker = make_gate()
    gate.run({"cv/state_now/off_auc": 0.74, "cv/tremor_now/auc": 0.65}, PRODUCTION,
             new_split="aaaa", production_split="aaaa")
    assert "release_gate_split" not in tracker.find("compare_production").tags
