"""stats.py against scipy, and the sizing functions against each other."""
import lib  # noqa: F401
import numpy as np
import pytest
from scipy import stats as sps

from lib import stats


@pytest.fixture(scope="module")
def samples():
    rng = np.random.default_rng(11)
    return rng.gamma(0.8, 1.5, 3_000), rng.gamma(0.8, 1.5, 3_200) + 0.1


def test_difference_matches_scipy(samples):
    """Estimate and p-value against scipy's standard error and the normal distribution."""
    a, b = samples
    est = stats.difference(a, b)
    se = np.sqrt(sps.sem(a) ** 2 + sps.sem(b) ** 2)
    assert est.diff == pytest.approx(b.mean() - a.mean(), rel=1e-12)
    assert est.se == pytest.approx(se, rel=1e-12)
    assert est.p == pytest.approx(2 * sps.norm.sf(abs(est.diff / se)), rel=1e-12)
    z = sps.norm.ppf(0.975)
    assert est.low == pytest.approx(est.diff - z * se, rel=1e-12)
    assert est.high == pytest.approx(est.diff + z * se, rel=1e-12)


def test_welch_matches_scipy(samples):
    a, b = samples
    est = stats.welch(a, b)
    ref = sps.ttest_ind(b, a, equal_var=False)
    assert est.p == pytest.approx(ref.pvalue, abs=1e-12)
    assert est.diff == pytest.approx(b.mean() - a.mean(), rel=1e-12)


def test_permutation_p_agrees_with_scipy_within_monte_carlo_error():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, 300)
    b = rng.normal(0.2, 1, 300)
    ours = stats.permutation_p(a, b, np.random.default_rng(1), n_resamples=4_000)
    ref = sps.permutation_test((a, b), lambda x, y, axis: np.mean(y, axis) - np.mean(x, axis),
                               n_resamples=4_000, rng=np.random.default_rng(2), alternative="two-sided").pvalue
    se = np.sqrt(max(ref, 1e-3) * (1 - ref) / 4_000)
    assert abs(ours - ref) < 4 * se + 0.01


def test_coverage_counts_intervals_containing_truth():
    assert stats.coverage([0, 1, 2], [1, 3, 4], 1.5) == pytest.approx(1 / 3)  # only (1, 3) contains 1.5


def test_sample_size_gives_the_power_it_was_asked_for():
    n = stats.sample_size_means(0.05, 1.2, 0.05, 0.80)
    assert stats.power_means(0.05, 1.2, n, 0.05) >= 0.80
    assert stats.power_means(0.05, 1.2, n - 50, 0.05) < 0.80


def test_mde_inverts_sample_size():
    n = stats.sample_size_means(0.03, 1.0, 0.05, 0.80)
    assert stats.mde_means(n, 1.0, 0.05, 0.80) == pytest.approx(0.03, rel=0.01)
