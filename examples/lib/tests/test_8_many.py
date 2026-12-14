"""Chapter 8's lib additions: the corrections against scipy and statsmodels, the Bonferroni intervals and the plan's
decision rule, the resampled tests against brute force, segment effects against stats.difference, the bandits' fixed-split
counts, and the readout's shape and planted truth."""
import lib  # noqa: F401

import numpy as np
import pytest
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from lib import bandits, corrections as c, metrics, segments, stats, world


def test_corrections_match_scipy_and_statsmodels():
    p = np.random.default_rng(1).random((50, 20)) ** 2
    for row in p:
        assert np.allclose(c.holm(row), multipletests(row, method="holm")[1])
        assert np.allclose(c.bonferroni(row), multipletests(row, method="bonferroni")[1])
        assert np.allclose(c.benjamini_hochberg(row), sps.false_discovery_control(row, method="bh"))
    assert np.allclose(c.holm(p), np.array([multipletests(r, method="holm")[1] for r in p]))  # batched on the last axis


def test_bonferroni_interval_is_at_one_minus_alpha_over_m():
    low, high = c.bonferroni_interval([0.0], [1.0], m=2, alpha=0.05)
    assert high[0] == pytest.approx(sps.norm.ppf(0.9875))  # two-sided 97.5%: one comparison of a family of two
    assert low[0] == pytest.approx(-sps.norm.ppf(0.9875))


def test_decision_rule_gives_stop_for_a_clear_primary_with_a_failed_guardrail():
    assert c.decision_rule(0.03, True, [True, True]) == "ship"
    assert c.decision_rule(0.03, True, [True, False]) == "stop"
    assert c.decision_rule(0.03, False, [True, True]) == "iterate"
    assert c.decision_rule(-0.03, False, [True]) == "stop"


def test_holm_rejects_a_later_test_only_after_the_earlier_ones():
    # The case that a per-rank level gets wrong: the second p-value is under its rank's level but the first is not.
    p = np.array([0.03, 0.04])
    assert not c.reject(p, "holm", 0.05).any()
    assert np.allclose(c.holm(p), [0.06, 0.06])


def test_resampled_tests_match_brute_force_resamples():
    num = np.random.default_rng(3).integers(0, 5, (30, 2)).astype(float)
    den = np.random.default_rng(4).integers(1, 4, (30, 2)).astype(float)
    runs, chunk = 7, 7
    ratio, var = c._resample_arm(num, den, runs, np.random.default_rng(9), chunk)
    draws = np.random.default_rng(9).integers(0, 30, size=(runs, 30))
    for r in range(runs):
        expected = metrics._arm_ratio(num[draws[r], 0], den[draws[r], 0])
        assert np.isclose(ratio[r, 0], expected[0]) and np.isclose(var[r, 0], expected[1])


def test_segment_effects_match_stats_difference():
    rng = np.random.default_rng(5)
    y = rng.gamma(2.0, 1.0, 400)
    membership = np.column_stack([np.arange(400) < 150, np.arange(400) >= 100])
    treated = rng.random((3, 400)) < 0.5
    diff, se, p = segments.segment_effects(y, treated, membership)
    for k in range(3):
        for s in range(2):
            rows = membership[:, s]
            a, b = y[rows & ~treated[k]], y[rows & treated[k]]
            est = stats.difference(a, b)
            assert np.isclose(diff[k, s], est.diff) and np.isclose(se[k, s], est.se)
            assert np.isclose(p[k, s], est.p)


def test_standard_segments_partition_each_attribute():
    users = world.make_users(2_000)
    names, membership = segments.standard_segments(users)
    assert len(names) == 15 and len(set(names)) == 15
    assert membership.shape == (2_000, 15)
    assert np.array_equal(membership.sum(axis=1), np.full(2_000, 5))  # one per attribute: city, platform, 2, 2, quintile


def test_fixed_split_loses_half_the_batch_at_the_gap():
    result = bandits.fixed_split((0.20, 0.22), np.random.default_rng(6), reps=4)
    assert np.allclose(result["lost"], 20 * 1_000 * 0.02)  # 20 days of 1,000 control users at a gap of 0.02
    assert np.all(result["users"] == 40_000)


def test_thompson_gives_fewer_orders_lost_than_the_fixed_split():
    thompson = bandits.thompson_batches((0.20, 0.22), np.random.default_rng(7), reps=50, draws=400)
    assert thompson["lost"].mean() < 400 * 0.5
    assert np.all(thompson["users"] == 40_000)


def test_readout_shape_and_planted_truth():
    readout = c.twenty_metric_readout(np.random.default_rng(8))
    assert len(c.NAMES) == 20 and len(c.PLANTED_NAMES) == 2 and len(set(c.NAMES)) == 20
    assert set(c.NAMES) >= set(metrics.METRICS)
    assert readout.num["control"].shape[1] == 20
    assert readout.num["control"].shape[0] + readout.num["treatment"].shape[0] == 40_000
    assert c.planted_truths() == pytest.approx({"notifications_opened_per_user": 0.06,
                                                "favourites_added_per_user": 0.05})
