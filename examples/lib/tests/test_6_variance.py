"""Chapter 6's lib additions: CUPED's theta and adjustment, regression adjustment agreeing with CUPED, CUPAC's fit on
history, post-stratification, and the warehouse sums reproducing the Python estimate exactly."""
import lib  # noqa: F401

import duckdb
import numpy as np
import pandas as pd

from lib import stats, variance, warehouse


def _pair(seed, n=4000, effect=0.5, slope=0.8):
    """Simulated arms: a covariate x, an outcome y = slope * x + effect * treatment + noise, arm 0 or 1."""
    rng = np.random.default_rng(seed)
    arm = np.repeat([0, 1], n // 2)
    x = rng.normal(10, 3, n)
    y = slope * x + effect * arm + rng.normal(0, 2, n)
    return y, x, arm


def test_theta_recovers_the_slope_and_arm_centring_removes_the_gap():
    y, x, arm = _pair(1)
    assert abs(variance.cuped_theta(y, x, arm=arm) - 0.8) < 0.1
    # A treatment that moves x too would bias the plain theta; the arm-centred one stays with the within-arm slope.
    x_moved = x + 5 * arm
    y_moved = 0.8 * x + 0.5 * arm + np.random.default_rng(2).normal(0, 2, len(x))
    assert abs(variance.cuped_theta(y_moved, x_moved, arm=arm) - 0.8) < 0.1


def test_adjusted_difference_is_raw_minus_theta_times_the_covariate_gap():
    y, x, arm = _pair(3)
    theta = variance.cuped_theta(y, x, arm=arm)
    adj = variance.cuped_adjust(y, x, theta)
    raw = y[arm == 1].mean() - y[arm == 0].mean()
    gap = x[arm == 1].mean() - x[arm == 0].mean()
    assert abs((adj[arm == 1].mean() - adj[arm == 0].mean()) - (raw - theta * gap)) < 1e-12
    assert stats.difference(adj[arm == 0], adj[arm == 1]).se < stats.difference(y[arm == 0], y[arm == 1]).se


def test_regression_adjustment_equals_cuped_with_the_pooled_within_arm_theta():
    for seed in (4, 5):
        y, x, arm = _pair(seed)
        theta = variance.cuped_theta(y, x, arm=arm)
        adj = variance.cuped_adjust(y, x, theta)
        cuped = stats.difference(adj[arm == 0], adj[arm == 1])
        reg = variance.regression_adjust(y, arm, x)
        assert abs(reg.diff - cuped.diff) < 1e-10
        assert abs(reg.se - cuped.se) / cuped.se < 0.01  # HC1 against the classical variance: close, not equal
        assert (reg.n_a, reg.n_b) == (cuped.n_a, cuped.n_b)


def test_cupac_fit_recovers_a_linear_rule_from_history_only():
    rng = np.random.default_rng(6)
    features = rng.normal(size=(500, 3))
    y = 1.5 + features @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 0.1, 500)
    predictor = variance.cupac_fit(features, y)
    assert np.allclose(predictor.coef, [1.5, 2.0, -1.0, 0.5], atol=0.05)
    assert np.allclose(predictor.predict(features), y, atol=0.5)


def test_post_stratified_difference_matches_the_weighted_stratum_means():
    rng = np.random.default_rng(7)
    strata = np.repeat(["Harbour", "Hill", "North"], [1000, 600, 400])
    arm = np.concatenate([rng.integers(0, 2, n) for n in (1000, 600, 400)])
    y = rng.normal(size=len(strata)) + arm * np.where(strata == "North", 1.0, 0.2)
    est = variance.stratified_difference(y, arm, strata)
    diffs, weights = [], []
    for s in ("Harbour", "Hill", "North"):
        m = strata == s
        diffs.append(y[m & (arm == 1)].mean() - y[m & (arm == 0)].mean())
        weights.append(m.sum() / len(y))
    assert abs(est.diff - np.dot(diffs, weights)) < 1e-12
    assert est.low < est.diff < est.high


def test_warehouse_sums_reproduce_the_python_cuped_estimate_exactly():
    y, x, arm = _pair(8, n=6000)
    yi, xi = np.rint(y * 3).astype("int64"), np.rint(x).astype("int64")  # integers, so the sums are exact
    frame = pd.DataFrame({"arm": np.where(arm == 1, "treatment", "control"), "y": yi, "x": xi})
    con = duckdb.connect()
    sums = warehouse.arm_sums(con, frame)
    for arm_name, m in (("control", arm == 0), ("treatment", arm == 1)):
        assert int(sums.loc[arm_name, "n"]) == int(m.sum())
        assert int(sums.loc[arm_name, "sum_yy"]) == int((yi[m] * yi[m]).sum())
        assert int(sums.loc[arm_name, "sum_xy"]) == int((xi[m] * yi[m]).sum())
    sql = warehouse.estimate_from_sums(sums)
    theta = variance.cuped_theta(yi, xi, arm=arm)
    py = stats.difference(*[variance.cuped_adjust(yi, xi, theta)[arm == a] for a in (0, 1)])
    assert abs(sql.diff - py.diff) < 1e-9
    assert abs(sql.low - py.low) < 1e-9 and abs(sql.high - py.high) < 1e-9


def test_cupac_features_put_the_lagged_orders_in_and_nothing_from_the_test():
    from types import SimpleNamespace
    rng = np.random.default_rng(9)
    table = SimpleNamespace(orders=rng.integers(0, 3, (5, 4)), sessions=rng.integers(0, 5, (5, 4)),
                            cents=rng.integers(0, 9000, (5, 4)))
    users = SimpleNamespace(is_new=np.array([1, 0, 1, 0, 1]), city=np.array([0, 1, 2, 0, 1]),
                            platform=np.array([1, 2, 0, 1, 2]))
    feats = variance.cupac_features(table, users)
    assert feats.shape == (5, 8)
    assert np.allclose(feats[:, 0], table.orders.sum(axis=1))  # column 0 is the lagged outcome
    assert np.allclose(feats[:, 2], table.cents.sum(axis=1) / 1000)
    assert np.array_equal(feats[:, 3], users.is_new)  # then the city and platform indicators
    assert np.array_equal(feats[:, 4:], np.column_stack([users.city == 1, users.city == 2,
                                                        users.platform == 1, users.platform == 2]))
    share = variance.in_sample_share(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert share == 1.0
