import numpy as np
import pytest

from model_pipeline.core.errors import ConfigError, ModelError
from model_pipeline.models import patient_baseline as pb

H = 3600
WINDOW_S = 360.0          # 10 windows an hour, so warm-up weights stay readable


def recording(n_hours=30, per_hour=10, features=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.concatenate([h * H + np.arange(per_hour) * WINDOW_S for h in range(n_hours)])
    x = rng.normal(size=(len(t), features)) + np.repeat(np.arange(n_hours), per_hour)[:, None] * 0.1
    return t, x.astype(np.float32)


def test_settings_fill_defaults_and_refuse_nonsense():
    assert pb.check_settings(None) == pb.DEFAULTS
    assert pb.check_settings({"mode": "rolling"})["window_h"] == 168
    for bad in ({"mode": "daily"}, {"window_h": 0}, {"warmup_h": -1}, {"window_h": 2.5}, {"colour": 1}):
        with pytest.raises(ConfigError, match="baseline"):
            pb.check_settings(bad)


def test_feature_stats_match_numpy_over_chunks():
    _, x = recording()
    mean, sd = pb.feature_stats([x[:37], x[37:200], x[200:]])
    np.testing.assert_allclose(mean, x.astype(np.float64).mean(0), rtol=1e-10)
    np.testing.assert_allclose(sd, x.astype(np.float64).std(0, ddof=1), rtol=1e-10)
    with pytest.raises(ModelError, match="at least 2"):
        pb.feature_stats([x[:1]])


def test_each_hour_is_relative_to_the_past_window_only():
    t, x = recording()
    s = pb.check_settings({"mode": "rolling", "window_h": 5, "warmup_h": 0})
    b = pb.rolling_baseline(t, x, pb.feature_stats([x]), s, WINDOW_S)
    hour = (t // H).astype(int)
    h = 12
    past = x[(hour >= h - 5) & (hour < h)].astype(np.float64)
    np.testing.assert_allclose(b.mean[h], past.mean(0), rtol=1e-5)
    np.testing.assert_allclose(1 / b.inv_sd[h], past.std(0), rtol=1e-4)
    rows = hour == h
    np.testing.assert_allclose(b.apply(t[rows], x[rows]), (x[rows] - past.mean(0)) / past.std(0), rtol=1e-4, atol=1e-5)


def test_the_future_never_changes_an_hour():
    t, x = recording()
    s = pb.check_settings({"mode": "rolling", "window_h": 8, "warmup_h": 2})
    cohort = pb.feature_stats([x])
    before = pb.rolling_baseline(t, x, cohort, s, WINDOW_S)
    changed = x.copy()
    changed[(t // H) >= 20] += 100.0                  # hours 20 onwards move wildly
    after = pb.rolling_baseline(t, changed, cohort, s, WINDOW_S)
    np.testing.assert_array_equal(before.mean[:21], after.mean[:21])   # hour 20 reads only hours 12-19
    np.testing.assert_array_equal(before.inv_sd[:21], after.inv_sd[:21])
    assert not np.allclose(before.mean[25], after.mean[25])


def test_with_no_past_an_hour_uses_the_cohort_and_the_warm_up_blends_it_in():
    t, x = recording()
    cohort = (np.full(4, 5.0), np.full(4, 2.0))
    b = pb.rolling_baseline(t, x, cohort, pb.check_settings({"mode": "rolling", "warmup_h": 3}), WINDOW_S)
    np.testing.assert_allclose(b.mean[0], 5.0)                          # the first hour has no past
    np.testing.assert_allclose(1 / b.inv_sd[0], 2.0)
    own = x[(t // H) == 0].astype(np.float64).mean(0)                   # hour 1: 10 own windows, weight of 30
    np.testing.assert_allclose(b.mean[1], (10 * own + 30 * 5.0) / 40, rtol=1e-5)
    none = pb.rolling_baseline(t, x, cohort, pb.check_settings({"mode": "rolling", "warmup_h": 0}), WINDOW_S)
    np.testing.assert_allclose(none.mean[0], 5.0)                       # nothing at all: still the cohort


def test_a_feature_that_never_varies_is_only_centred():
    t, x = recording()
    x[:, 2] = 7.0
    s = pb.check_settings({"mode": "rolling", "warmup_h": 0})
    b = pb.rolling_baseline(t, x, pb.feature_stats([x]), s, WINDOW_S)
    out = b.apply(t, x)
    assert np.isfinite(out).all() and np.abs(out[:, 2]).max() < 1e-4 and np.all(b.inv_sd[1:, 2] == 1.0)


def test_sums_of_the_earlier_hours_give_the_same_normal_as_every_window():
    """What a live service relies on: keep the past as sums per hour, send only the new hours' windows."""
    t, x = recording()
    s = pb.check_settings({"mode": "rolling", "window_h": 8, "warmup_h": 2})
    cohort = pb.feature_stats([x])
    late = (t // H) >= 17
    everything = pb.rolling_baseline(t, x, cohort, s, WINDOW_S)
    kept = pb.hour_sums(t[~late], x[~late])
    new_only = pb.rolling_baseline(t[late], x[late], cohort, s, WINDOW_S, history=kept)
    np.testing.assert_array_equal(new_only.apply(t[late], x[late]), everything.apply(t[late], x[late]))
    # Only the last window_h hours of sums matter.
    trimmed = pb.rolling_baseline(t[late], x[late], cohort, s, WINDOW_S, history=kept.since(17 - 8))
    np.testing.assert_allclose(trimmed.apply(t[late], x[late]), everything.apply(t[late], x[late]),
                               rtol=1e-5, atol=1e-6)


def test_hour_sums_merge_by_hour_and_keep_only_the_recent_ones():
    t, x = recording(n_hours=6)
    hour = t // H
    whole = pb.hour_sums(t, x)
    parts = pb.hour_sums(t[hour < 2], x[hour < 2]).merge(pb.hour_sums(t[hour >= 2], x[hour >= 2]))
    assert (parts.first_hour, parts.hours, whole.first_hour, whole.hours) == (0, 6, 0, 6)
    for a, b in ((parts.count, whole.count), (parts.s1, whole.s1), (parts.s2, whole.s2)):
        np.testing.assert_array_equal(a, b)
    twice = whole.merge(whole)                          # the same hour from both sides is added
    np.testing.assert_array_equal(twice.count, 2 * whole.count)
    gap = pb.hour_sums(t[hour == 0], x[hour == 0]).merge(pb.hour_sums(t[hour == 5], x[hour == 5]))
    assert gap.hours == 6 and gap.count[1:5].sum() == 0  # the hours between are empty rows
    recent = whole.since(4)
    assert (recent.first_hour, recent.hours) == (4, 2)
    np.testing.assert_array_equal(recent.s1, whole.s1[4:])
    assert whole.since(99).hours == 0 and whole.since(-5).hours == 6
    empty = pb.hour_sums(t[:0], x[:0])
    assert empty.hours == 0 and empty.merge(whole) is whole and whole.merge(empty) is whole
    with pytest.raises(ModelError, match="features"):
        whole.merge(pb.hour_sums(t, x[:, :2]))


def test_history_must_end_before_the_windows_it_comes_with():
    t, x = recording(n_hours=6)
    s = pb.check_settings({"mode": "rolling"})
    cohort = pb.feature_stats([x])
    late = (t // H) >= 3
    with pytest.raises(ModelError, match="earlier hours"):
        pb.rolling_baseline(t[late], x[late], cohort, s, WINDOW_S, history=pb.hour_sums(t, x))   # would count twice
    with pytest.raises(ModelError, match="feature rows"):
        pb.hour_sums(t, x[:-1])
    # No windows to score yet: the history alone is a normal, and nothing fails.
    b = pb.rolling_baseline(t[:0], x[:0], cohort, s, WINDOW_S, history=pb.hour_sums(t, x))
    assert b.first_hour == 0 and len(b.mean) == 6


def test_normalised_reads_slices_and_rows_like_apply():
    t, x = recording()
    s = pb.check_settings({"mode": "rolling"})
    b = pb.rolling_baseline(t, x, pb.feature_stats([x]), s, WINDOW_S)
    view = pb.Normalised(x, t, b)
    assert len(view) == len(x) and view.shape == x.shape
    np.testing.assert_array_equal(view[10:40], b.apply(t[10:40], x[10:40]))
    rows = np.array([3, 50, 120])
    np.testing.assert_array_equal(view[rows], b.apply(t[rows], x[rows]))
