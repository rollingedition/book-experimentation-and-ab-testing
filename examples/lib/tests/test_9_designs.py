"""Tests for chapter 9's designs.py: the relative effects, the windows, the split gate, clusters and switchbacks."""
from types import SimpleNamespace

import numpy as np
import pytest

from lib import designs


def test_relative_is_the_difference_over_the_control_mean():
    a = np.array([0.9, 1.0, 1.1, 1.0])
    r = designs.relative(a, a * 1.5)
    assert r.rel == pytest.approx(0.5)
    assert (r.n_a, r.n_b) == (4, 4)


def test_p_text_and_pct_format():
    assert designs.p_text(0.0412) == "0.041"
    assert designs.p_text(0.0004) == "< 0.001"
    assert designs.pct(0.0496) == "+5.0%"
    assert designs.pct(-0.0125) == "-1.2%"


def test_share_text_prints_count_runs_share_and_interval():
    text = designs.share_text(112, 2000)
    assert text.startswith("112 of 2,000 (5.6%, [")


def test_at_offsets_and_in_window_agree():
    days = np.arange(-2, 10)
    first = np.array([0, 3, 5])
    by_day = np.arange(len(days) * 3, dtype=float).reshape(len(days), 3)
    offsets = np.arange(4)
    picked = designs.at_offsets(by_day, days, first, offsets)
    assert picked.shape == (3, 4)
    assert picked[1, 2] == by_day[days.tolist().index(3 + 2), 1]
    summed = designs.in_window(by_day, days, first, 0, 4)
    assert np.allclose(summed, picked.sum(axis=1))


def test_in_window_excludes_days_before_the_start():
    days = np.arange(-3, 3)
    by_day = np.ones((len(days), 2))
    assert np.allclose(designs.in_window(by_day, days, np.array([0, 0]), 0, 10), 3.0)


def test_icc_is_one_when_groups_are_constant_and_small_without_group_effect():
    groups = np.repeat(np.arange(4), 500)
    values = np.repeat(np.array([0.0, 1.0, 2.0, 3.0]), 500)
    assert designs.icc_oneway(values, groups) == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    assert abs(designs.icc_oneway(rng.normal(size=2000), groups)) < 0.02


def test_cluster_power_is_the_size_under_no_effect_and_high_under_a_large_one():
    null = designs.cluster_power(6, 1.0, 0.0, 0.0, 100, 1_000, np.random.default_rng(2))
    assert 0.02 < null < 0.09
    large = designs.cluster_power(6, 1.0, 2.0, 0.0, 100, 500, np.random.default_rng(3))
    assert large > 0.95


def test_split_gate_passes_a_fair_split_and_fails_a_broken_one(capsys):
    labels = np.array(["control"] * 500 + ["treatment"] * 500)
    designs.split_gate(labels, ("control", "treatment"), (0.5, 0.5))
    assert "split check (SRM), p: " in capsys.readouterr().out
    broken = np.array(["control"] * 900 + ["treatment"] * 100)
    with pytest.raises(AssertionError):
        designs.split_gate(broken, ("control", "treatment"), (0.5, 0.5))


def test_switchback_schedule_is_balanced_per_city():
    schedule = designs.switchback_schedule(3, 14, np.random.default_rng(4))
    assert schedule.shape == (3, 14)
    assert (schedule.sum(axis=1) == 7).all()


def test_switchback_arms_multiply_only_treated_city_days():
    schedule = np.array([[True, False], [False, True]])
    city = np.array([0, 1, 0])
    control, sw = designs.switchback_arms(schedule, city, multiplier=1.5)
    assert np.allclose(control.mult(np.arange(2)), 1.0)
    assert np.allclose(sw.mult(np.arange(2)), [[1.5, 1.0], [1.0, 1.5], [1.5, 1.0]])


def test_block_values_take_the_treated_arm_on_treated_blocks():
    schedule = np.array([[True, False], [False, False]])
    city = np.array([0, 0, 1, 1])
    orders = np.array([[1, 1], [1, 1], [2, 2], [2, 2]], dtype=float)
    tables = {"control": SimpleNamespace(orders=orders), "switchback": SimpleNamespace(orders=orders * 10)}
    values = designs.block_values(tables, city, schedule, "control", "switchback")
    assert values.tolist() == [[10.0, 1.0], [2.0, 2.0]]



def test_courier_backlog_carries_a_share_of_the_burst_into_the_next_hour():
    orders = np.array([[20.0, 0.0, 0.0]])
    minutes = designs.courier_backlog_minutes(orders, np.ones_like(orders), capacity=10.0, carry=0.5, travel=5.0)
    assert minutes[0] == pytest.approx([5.0, 35.0, 5.0])


def test_global_effect_is_zero_when_treatment_changes_no_work():
    orders = np.full((2, 50), 12.0)
    assert designs.global_minutes_effect(orders, 10.0, 0.5, 5.0, work=1.0) == pytest.approx(0.0)
    assert designs.global_minutes_effect(orders, 10.0, 0.5, 5.0, work=0.5) < 0


def test_block_means_wash_out_drops_the_first_hour_after_a_switch():
    schedule = np.array([[True, False]])
    orders = np.ones((1, 4))
    minutes = np.array([[1.0, 2.0, 3.0, 4.0]])
    treated, control, dropped = designs.block_means(minutes, orders, schedule, block=2, wash=0)
    assert treated.tolist() == [1.5] and control.tolist() == [3.5] and dropped == 0.0
    treated, control, dropped = designs.block_means(minutes, orders, schedule, block=2, wash=1)
    assert treated.tolist() == [1.5] and control.tolist() == [4.0] and dropped == pytest.approx(0.25)


def test_minutes_text_prints_the_difference_its_interval_and_both_block_counts():
    est = SimpleNamespace(diff=-1.0, low=-1.2, high=-0.8, n_a=5, n_b=6)
    assert designs.minutes_text(est) == "-1.0 min (95% interval [-1.2, -0.8]), n = 6 treated and 5 control blocks"


def test_icc_interval_brackets_the_estimate_and_narrows_with_more_groups():
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(3), 400)
    values = rng.normal(size=1200) + np.repeat(rng.normal(scale=0.3, size=3), 400)
    low, high = designs.icc_interval(values, groups)
    assert low < designs.icc_oneway(values, groups) < high
    groups_many = np.repeat(np.arange(30), 40)
    low_many, high_many = designs.icc_interval(values, groups_many)
    assert high_many - low_many < high - low


def test_signed_minutes_drops_the_sign_when_the_value_rounds_to_zero():
    assert designs.signed_minutes(-0.04) == "0.0"
    assert designs.signed_minutes(0.26) == "+0.3"
    assert designs.signed_minutes(-1.24) == "-1.2"


def test_switchback_fit_recovers_a_planted_effect_within_city_and_day():
    rng = np.random.default_rng(6)
    schedule = designs.switchback_schedule(3, 14, rng)
    levels = rng.normal(scale=0.5, size=3)[:, None] + rng.normal(scale=0.5, size=14)[None, :]
    values = 1.0 + levels + 0.1 * schedule + rng.normal(scale=0.01, size=schedule.shape)
    est = designs.switchback_fit(values, schedule)
    control_mean = values[~schedule].mean()
    assert est.rel == pytest.approx(0.1 / control_mean, abs=0.01)
    assert est.low < 0.1 / control_mean < est.high
    assert (est.n_a, est.n_b) == (21, 21)


def test_every_redrawn_schedule_treats_half_of_each_citys_days_and_a_planted_effect_is_significant():
    rng = np.random.default_rng(7)
    schedule = designs.switchback_schedule(3, 14, rng)
    values = 1.0 + 0.5 * schedule + rng.normal(scale=0.05, size=schedule.shape)
    for _ in range(50):
        assert (designs.switchback_schedule(3, 14, rng).sum(axis=1) == 7).all()
    assert designs.schedule_p(values, schedule, rng, 200) < 0.01


def test_all_treated_world_is_never_faster_and_is_slower_at_lunch():
    worlds = designs.world_minutes_by_hour("delivery-discount")
    assert (worlds["all treated"] >= worlds["all control"]).all()
    assert worlds["all treated"][12] > worlds["all control"][12]
