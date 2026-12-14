"""The chapter 5 metric code: ratio metrics, the delta method, the bootstrap check and capping, on small tables."""
import dataclasses

import lib  # noqa: F401
import numpy as np
import pytest

from lib import metrics, world


def make_table(n=2_000, days=5, seed=3):
    """A small observed table with two arms of n/2 users each, all numbers drawn from a fixed generator."""
    rng = np.random.default_rng(seed)
    sessions = rng.poisson(20, (n, days)).astype(np.int64)
    orders = rng.binomial(sessions, 0.03).astype(np.int64)
    cancelled = rng.binomial(orders, 0.05).astype(np.int64)
    cents = orders * rng.integers(1_000, 5_000, (n, days))
    arm = np.where(np.arange(n) < n // 2, "control", "treatment")
    return world.DailyTable(days=np.arange(days), uidx=np.arange(n), placed=orders + cancelled, cancelled=cancelled,
                            orders=orders, sessions=sessions, cents=cents, minutes=orders * 20,
                            hour=np.zeros((n, days), dtype=np.int64), arm=arm)


@pytest.fixture(scope="module")
def table():
    return make_table()


ARMS = ("control", "treatment")


def test_registry_kinds_are_consistent():
    """A mean has no denominator, a ratio has one, and a rate is counted per user."""
    for name in sorted(metrics.METRICS):
        spec = metrics.METRICS[name]
        assert spec.kind in {"mean", "ratio", "rate"}
        assert (spec.denominator is None) == (spec.kind in {"mean", "rate"})


def test_mean_metric_is_orders_per_user(table):
    """The mean kind's numerator sums per user, and its ratio of sums is the mean of orders_per_user."""
    num, den = metrics.metric_sums(table, metrics.METRICS["orders_per_user"], ARMS)
    expected = metrics.orders_per_user(table, ARMS)
    for arm in ARMS:
        assert np.array_equal(num[arm], expected[arm])
        assert num[arm].sum() / den[arm].sum() == pytest.approx(expected[arm].mean(), rel=1e-12)


def test_rate_metric_counts_users_with_an_order(table):
    """A rate's numerator is the share of users with a positive total, so the metric is that share."""
    num, den = metrics.metric_sums(table, metrics.METRICS["users_ordering"], ARMS)
    for arm in ARMS:
        total = metrics.user_sums(table, "orders", ARMS)[arm]
        assert set(np.unique(num[arm])) <= {0.0, 1.0}
        assert num[arm].sum() == np.count_nonzero(total > 0)


def test_ratio_difference_is_difference_of_ratios(table):
    """The ratio estimate's diff is arm B's ratio of sums minus arm A's, with the arm sizes it was given."""
    num, den = metrics.metric_sums(table, metrics.METRICS["basket_cents_per_order"], ARMS)
    est = metrics.ratio(num, den, ARMS)
    ratio_c = num["control"].sum() / den["control"].sum()
    ratio_t = num["treatment"].sum() / den["treatment"].sum()
    assert est.diff == pytest.approx(ratio_t - ratio_c, rel=1e-12)
    assert est.n_a == len(num["control"]) and est.n_b == len(num["treatment"])
    assert est.low < est.diff < est.high
    assert est.se == pytest.approx(metrics.delta_se(num, den, ARMS), rel=1e-12)


def test_delta_se_matches_bootstrap_se():
    """On a large sample the delta-method SE of a ratio is within 5% of the bootstrap's standard deviation."""
    rng = np.random.default_rng(7)
    n = 4_000
    den = rng.gamma(4.0, 1.0, n)
    num = den * 2_500 + rng.normal(0, 3_000, n)  # a ratio near 2,500 with per-user noise
    num_arms, den_arms = {"control": num, "treatment": num}, {"control": den, "treatment": den}
    delta = metrics.delta_se(num_arms, den_arms, ARMS)
    draws = []
    boot = np.random.default_rng(8)
    for _ in range(400):
        idx = boot.integers(0, n, n)
        draws.append(num[idx].sum() / den[idx].sum())
    # The bootstrap SE of one arm; the difference of two identical arms has the same standard deviation times sqrt(2).
    assert delta / np.sqrt(2) == pytest.approx(np.std(draws, ddof=1), rel=0.05)


def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    """The percentile interval of a mean brackets the sample mean, and the same stream gives the same interval."""
    values = np.random.default_rng(11).gamma(2.0, 3.0, (3_000, 1))
    first = metrics.bootstrap_ci((values,), lambda s: s[:, 0] / len(values), world.stream("test/5/boot"), n_resamples=500)
    again = metrics.bootstrap_ci((values,), lambda s: s[:, 0] / len(values), world.stream("test/5/boot"), n_resamples=500)
    assert first == again
    assert first[0] < values.mean() < first[1]


def test_cap_threshold_uses_history_only():
    """The cap is a whole number from the history values alone, so changing any test value leaves it the same."""
    history = np.arange(1, 1_001, dtype=float)
    threshold = metrics.cap_threshold(history, q=0.99)
    assert isinstance(threshold, int)
    assert threshold == int(np.ceil(np.quantile(history, 0.99)))
    # A cap computed from some other data would differ; this one is a function of the history argument only.
    assert metrics.cap_threshold(history.copy(), q=0.99) == threshold


def test_cap_leaves_small_values_and_sets_large_ones():
    """Values at or below the threshold are unchanged, and values above it become the threshold."""
    values = np.array([100.0, 500.0, 9_000.0, 20_000.0])
    capped = metrics.cap(values, 9_000)
    assert np.array_equal(capped, np.array([100.0, 500.0, 9_000.0, 9_000.0]))


def test_window_keeps_only_masked_days(table):
    """The window's per-day columns are cut the same way, so its sums are the sums over the kept days."""
    mask = np.array([False, True, True, True, True])
    kept = metrics.window(table, mask)
    assert kept.orders.shape == (table.orders.shape[0], 4)
    assert kept.cents.shape == kept.orders.shape
    assert np.array_equal(kept.days, table.days[mask])
    assert np.array_equal(metrics.user_sums(kept, "orders", ARMS)["control"],
                          table.orders[:len(table.arm) // 2, mask].sum(axis=1))


def test_missing_arm_raises(table):
    """A metric for an arm with no users is an error, not an empty estimate."""
    with pytest.raises(ValueError):
        metrics.user_sums(table, "orders", ("control", "banner_a"))


def test_random_user_splits_are_seeded_and_balanced():
    """Each split is a boolean array over the users, about half treated, the same from the same seeded stream."""
    first = list(metrics.random_user_splits(2_000, 3, np.random.default_rng(11), chunk=2))
    again = list(metrics.random_user_splits(2_000, 3, np.random.default_rng(11), chunk=3))
    assert len(first) == 3 and all(s.shape == (2_000,) and s.dtype == bool for s in first)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert all(abs(s.mean() - 0.5) < 0.05 for s in first)
    assert not np.array_equal(first[0], first[1])


def test_potential_difference_per_user_and_capped(table):
    """Treated minus control per user over the days, and with a cap applied to each user-day first."""
    control = dataclasses.replace(table, cents=np.array([[100, 0], [0, 50]]), uidx=np.arange(2))
    treated = dataclasses.replace(table, cents=np.array([[300, 10], [0, 5_000]]), uidx=np.arange(2))
    assert np.array_equal(metrics.potential_difference(control, treated), [210.0, 4_950.0])
    assert np.array_equal(metrics.potential_difference(control, treated, threshold=1_000), [210.0, 950.0])
    other = dataclasses.replace(treated, uidx=np.array([5, 6]))
    with pytest.raises(ValueError):
        metrics.potential_difference(control, other)
