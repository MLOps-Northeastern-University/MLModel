import math

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from model_pipeline.core.errors import ConfigError
from model_pipeline.core.metrics import (above_chance, auc, auc_per_patient, balanced_accuracy, confusion, label_scores,
                                         macro_f1, mae, mean_scores, rank_scores, spearman)


def test_auc_equals_scikit_learn_including_ties():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(2, 200))
        y = rng.random(n) < rng.random()
        score = np.round(rng.random(n), int(rng.integers(1, 4)))        # rounding makes ties
        if 0 < y.sum() < n:
            assert auc(y, score) == pytest.approx(roc_auc_score(y, score), abs=1e-12)


def test_the_class_scores_equal_scikit_learn():
    rng = np.random.default_rng(1)
    for _ in range(50):
        k = int(rng.integers(2, 8))
        n = int(rng.integers(1, 120))
        y = rng.integers(0, k, n)
        predicted = np.where(rng.random(n) < 0.5, y, rng.integers(0, k, n))
        np.testing.assert_array_equal(confusion(y, predicted, k), confusion_matrix(y, predicted, labels=range(k)))
        assert balanced_accuracy(y, predicted, k) == pytest.approx(balanced_accuracy_score(y, predicted))
        assert macro_f1(y, predicted, k) == pytest.approx(f1_score(y, predicted, average="macro", zero_division=0))


def test_spearman_and_mae_equal_scipy_and_numpy():
    rng = np.random.default_rng(2)
    for _ in range(50):
        n = int(rng.integers(3, 100))
        a = rng.integers(-3, 4, n).astype(float)                          # diary scores: many ties
        b = rng.random(n) * 6 - 3
        if len(np.unique(a)) > 1:
            assert spearman(a, b) == pytest.approx(spearmanr(a, b).statistic, abs=1e-12)
        assert mae(a, b) == pytest.approx(np.abs(a - b).mean())
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3])) and math.isnan(mae([], []))


def test_auc_is_nan_without_both_answers_and_refuses_mismatched_inputs():
    assert math.isnan(auc([True, True], [0.1, 0.2])) and math.isnan(auc([], []))
    with pytest.raises(ConfigError, match="same length"):
        auc([True, False], [0.1])


def test_within_averages_each_patients_own_score_skipping_those_with_one_answer():
    groups = ["A"] * 4 + ["B"] * 4 + ["C"] * 2
    y = [1, 0, 1, 0, 1, 1, 0, 0, 1, 1]
    score = [0.9, 0.1, 0.8, 0.2, 0.1, 0.2, 0.9, 0.8, 0.5, 0.5]      # A perfect, B backwards, C one answer
    assert auc_per_patient(groups, y, score) == pytest.approx(0.5)
    assert math.isnan(auc_per_patient(["C", "C"], [1, 1], [0.1, 0.2]))


def test_label_scores_for_the_state():
    probs = np.eye(3)[[0, 1, 1, 0, 1, 0]]                            # one-hot predictions: off, on, dyskinetic
    y = np.array([0, 1, 2, np.nan, 1, 2])                            # the last hour: dyskinetic predicted as OFF
    s = label_scores("state_now", y, probs, ["A", "A", "A", "B", "B", "B"], no_dbs=np.array([1, 1, 1, 0, 0, 0]))
    assert s["hours"] == 5                                            # the NaN hour is left out
    # OFF: the one OFF hour scores 1, but so does the dyskinetic hour predicted as OFF: (3 + 0.5) / 4.
    assert s["off_auc"] == pytest.approx(0.875) and s["off_auc_no_dbs"] == 1
    # ON: both ON hours score 1, as does the dyskinetic hour predicted as ON: (2 + 2 + 0.5 + 0.5) / 6.
    assert s["on_auc"] == pytest.approx(5 / 6)
    assert s["recall_off"] == 1 and s["recall_on"] == 1 and s["recall_dyskinetic"] == 0
    assert s["precision_off"] == pytest.approx(1 / 2) and math.isnan(s["precision_dyskinetic"])   # never predicted
    assert s["score_mae"] == pytest.approx(3 / 5)                    # off by 1 point in one hour, 2 in another
    assert s["balanced_accuracy"] == pytest.approx(2 / 3) and 0 < s["macro_f1"] < 1
    assert s["score_spearman"] == pytest.approx(spearmanr([-1, 0, 1, 0, 1], [-1, 0, 0, 0, -1]).statistic)
    assert {"balanced_accuracy_per_patient", "macro_f1_per_patient", "score_spearman_per_patient",
            "score_mae_per_patient"} <= set(s)
    # A class no hour has as its answer has no recall.
    no_dyskinetic = label_scores("state_now", [0, 1], np.eye(3)[[0, 1]], ["A", "A"])
    assert math.isnan(no_dyskinetic["recall_dyskinetic"]) and no_dyskinetic["recall_off"] == 1


def test_label_scores_for_tremor_and_sleep():
    tremor = label_scores("tremor_now", [0, 1, 2], np.eye(3), ["A"] * 3)
    assert tremor["any_tremor_auc"] == 1 and tremor["score_spearman"] == 1 and tremor["score_mae"] == 0
    sleep = label_scores("sleep_now", [0, 1], np.eye(2), ["A", "A"])
    assert sleep["asleep_auc"] == 1 and sleep["recall_asleep"] == 1
    assert not any(m.startswith("score_") for m in sleep)              # sleep has no diary score
    with pytest.raises(ConfigError, match="probabilities are"):
        label_scores("sleep_now", [0, 1], np.eye(3), ["A", "A"])


def test_mean_scores_ignores_nan_parts():
    out = mean_scores({1: {"state_now": {"off_auc": 0.6, "x": math.nan}}, 2: {"state_now": {"off_auc": 0.8}}})
    assert out["state_now"]["off_auc"] == pytest.approx(0.7) and math.isnan(out["state_now"]["x"])


def test_errors_and_spreads_are_better_lower_and_everything_else_higher():
    from model_pipeline.core.metrics import higher_is_better
    assert higher_is_better("cv/state_now/off_auc_per_patient") and higher_is_better("macro_f1")
    assert not higher_is_better("cv/state_now/score_mae") and not higher_is_better("score_mae_per_patient")
    assert not higher_is_better("cv/state_now/off_auc_fold_sd")


def test_bad_inputs_are_refused_not_scored():
    with pytest.raises(ConfigError, match="finite"):
        auc([True, False, True], [0.1, float("nan"), 0.3])              # scikit-learn refuses this too
    with pytest.raises(ConfigError, match="class indices"):
        label_scores("tremor_now", [0, 3], np.eye(3)[[0, 1]], ["A", "A"])
    with pytest.raises(ConfigError, match="class indices"):
        label_scores("tremor_now", [0, 1.5], np.eye(3)[[0, 1]], ["A", "A"])
    with pytest.raises(ConfigError, match="one value per hour"):
        label_scores("state_now", [0, 1], np.eye(3)[[0, 1]], ["A", "A"], no_dbs=np.array([True]))
    with pytest.raises(ConfigError, match="probabilities are"):
        label_scores("state_now", [0, 1], np.eye(7)[[0, 3]], ["A", "A"])   # a 7-class state output
    with pytest.raises(ConfigError, match="class indices"):
        label_scores("state_now", [0, 3], np.eye(3)[[0, 1]], ["A", "A"])   # 3 was ON before, no class now


# ---- the ranking score --------------------------------------------------------------------------

def _rank_input(off=0.75, dys=0.6, state_ba=0.5, tremor=0.7, tremor_ba=1 / 3):
    return {"state_now": {"off_auc_per_patient": off, "dyskinetic_auc_per_patient": dys, "balanced_accuracy": state_ba},
            "tremor_now": {"any_tremor_auc_per_patient": tremor, "balanced_accuracy": tremor_ba}}


def test_rank_score_measures_each_part_above_its_own_chance_and_weighs_state_and_tremor_the_same():
    out = rank_scores(_rank_input())
    state = np.mean([(0.75 - 0.5) / 0.5, (0.6 - 0.5) / 0.5, (0.5 - 1 / 3) / (2 / 3)])
    tremor = np.mean([(0.7 - 0.5) / 0.5, 0.0])                          # balanced accuracy at chance: 0
    assert out["state_score"] == pytest.approx(state)
    assert out["tremor_score"] == pytest.approx(tremor)
    assert out["rank_score"] == pytest.approx((state + tremor) / 2)


def test_a_model_that_always_says_on_ranks_below_one_whose_top_pick_is_right():
    always_on = rank_scores(_rank_input(state_ba=1 / 3, tremor_ba=1 / 3))
    right = rank_scores(_rank_input(state_ba=0.55, tremor_ba=0.5))
    assert right["rank_score"] > always_on["rank_score"]


def test_a_missing_part_makes_its_score_nan_so_it_cant_rank_higher():
    scores = _rank_input()
    del scores["tremor_now"]["balanced_accuracy"]
    out = rank_scores(scores)
    assert math.isfinite(out["state_score"]) and math.isnan(out["tremor_score"]) and math.isnan(out["rank_score"])
    assert rank_scores({"sleep_now": {"asleep_auc": 0.9}}) == {}
    # Choosing an epoch on a few patients: the parts there are.
    lenient = rank_scores(scores, every_part=False)
    assert lenient["tremor_score"] == pytest.approx((0.7 - 0.5) / 0.5)
    assert lenient["rank_score"] == pytest.approx((lenient["state_score"] + lenient["tremor_score"]) / 2)


def test_above_chance_is_zero_at_chance_and_one_when_perfect():
    assert above_chance(0.5, 0.5) == 0 and above_chance(1.0, 0.5) == 1 and above_chance(0.25, 0.5) == -0.5
