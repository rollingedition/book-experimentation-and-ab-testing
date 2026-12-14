"""Chapter 4's lib additions: the rate formula inverts to its power, the ASOS final time points, and the simulated
tests' p-values behave as p-values."""
import lib  # noqa: F401
import math

import numpy as np
from scipy import stats as sps

from lib import power


def rate_power(p1, p2, n, alpha=0.05):
    """The power the rate formula promises at n users per arm: the inverse of sample_size_rates."""
    pbar = (p1 + p2) / 2
    null_sd = math.sqrt(2 * pbar * (1 - pbar))
    alt_sd = math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return sps.norm.cdf((abs(p2 - p1) * math.sqrt(n) - sps.norm.ppf(1 - alpha / 2) * null_sd) / alt_sd)


def test_rate_sample_size_gives_the_power_it_was_asked_for():
    """At the returned n the formula's power is at least 0.80, and one user fewer per arm falls below it."""
    for p1, p2 in [(0.31, 0.3255), (0.10, 0.105), (0.5, 0.45)]:
        n = power.sample_size_rates(p1, p2)
        assert rate_power(p1, p2, n) >= 0.80
        assert rate_power(p1, p2, n - 1) < 0.80


def test_rate_sample_size_matches_the_mean_formula_for_near_rates():
    """For small rate differences, the rate formula's n is close to the normal means formula's n on the 0/1 outcome."""
    from lib import stats
    p1, p2 = 0.31, 0.3255
    sd = math.sqrt(p1 * (1 - p1))
    assert abs(power.sample_size_rates(p1, p2) - stats.sample_size_means(p2 - p1, sd)) / stats.sample_size_means(
        p2 - p1, sd) < 0.02


def test_asos_final_takes_one_row_per_series_at_its_last_time_point():
    """396 series, each read at its largest time point, with the 15 final rows lacking control variance flagged."""
    raw = power.load_asos()
    final = power.asos_final(raw)
    assert len(final) == 396
    last = raw.groupby(power.SERIES)["time_since_start"].max()
    merged = final.set_index(power.SERIES)
    assert (merged["time_since_start"] == last.loc[merged.index]).all()
    assert int((~final.has_control_variance).sum()) == 15


def test_simulated_tests_return_one_p_value_per_test_in_range():
    """Every simulated test gives one difference and one p-value between 0 and 1; a zero effect gives about 5% significant."""
    from lib import world
    rng = world.stream("test/power/simulated-tests")
    pool = np.random.default_rng(3).poisson(1.0, 5_000).astype(float)
    diffs, pvalues = power.simulated_tests(pool, pool, 2_000, rng, 200)
    assert diffs.shape == pvalues.shape == (200,)
    assert ((pvalues >= 0) & (pvalues <= 1)).all()
    assert 0.0 <= np.mean(pvalues < 0.05) <= 0.12
