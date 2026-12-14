"""Differences between two arms, their intervals, and the sample sizes that size a test.

Normal approximations are used throughout the chapters that rely on them. Welch's test and the permutation
test are here for the comparisons in chapter 2. Every function takes its randomness, if any, as an explicit
Generator, never from global state.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


@dataclass(frozen=True)
class Estimate:
    """The difference between arm b and arm a, with its uncertainty.

    `diff` is mean(b) - mean(a). `se` is its standard error, `low` and `high` the interval, `p` the two-sided
    p-value under the null of no difference, and `n_a`, `n_b` the sizes of the two arms.
    """

    diff: float
    se: float
    low: float
    high: float
    p: float
    n_a: int
    n_b: int


def difference(a, b, alpha=0.05):
    """Estimate mean(b) - mean(a) with a normal-approximation interval at level 1 - alpha.

    The standard error uses each arm's own variance (unequal variances), with the sample variance
    (ddof=1). At the sizes in this book, the normal critical value is within a rounding error of the t value.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = b.mean() - a.mean()
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = sps.norm.ppf(1 - alpha / 2)
    p = 2 * sps.norm.sf(abs(diff / se))
    return Estimate(float(diff), se, float(diff - z * se), float(diff + z * se), float(p), len(a), len(b))


def welch(a, b, alpha=0.05):
    """Estimate mean(b) - mean(a) with Welch's t-test: the t interval and p-value from scipy.

    Degrees of freedom follow the Welch-Satterthwaite formula, so the interval uses a t critical value.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    diff = b.mean() - a.mean()
    t = sps.t.ppf(1 - alpha / 2, df)
    p = sps.ttest_ind(b, a, equal_var=False).pvalue
    return Estimate(float(diff), se, float(diff - t * se), float(diff + t * se), float(p), len(a), len(b))


def permutation_p(a, b, rng, n_resamples, batch=500):
    """Two-sided permutation p-value for mean(b) - mean(a).

    Pools the two arms and relabels at random, `batch` relabellings at a time, so memory stays at
    batch x (n_a + n_b) values however many resamples are drawn. The observed difference counts as one
    of the relabellings (the +1 in numerator and denominator), which keeps the p-value above zero.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    pooled = np.concatenate([a, b])
    n_a = len(a)
    observed = abs(b.mean() - a.mean())
    count = 0
    done = 0
    while done < n_resamples:
        m = min(batch, n_resamples - done)
        shuffled = rng.permuted(np.tile(pooled, (m, 1)), axis=1)
        diffs = np.abs(shuffled[:, n_a:].mean(axis=1) - shuffled[:, :n_a].mean(axis=1))
        count += int(np.count_nonzero(diffs >= observed - 1e-12))
        done += m
    return (count + 1) / (n_resamples + 1)


def coverage(lows, highs, truth):
    """Share of intervals (lows[i], highs[i]) that contain the true value."""
    lows = np.asarray(lows, dtype=float)
    highs = np.asarray(highs, dtype=float)
    return float(np.mean((lows <= truth) & (truth <= highs)))


def _z_crit(alpha):
    return sps.norm.ppf(1 - alpha / 2)


def sample_size_means(delta, sd, alpha=0.05, power=0.80):
    """Users per arm to detect a difference `delta` in means with standard deviation `sd`.

    Two-sided normal formula with equal arms: n = 2 (z_{1-alpha/2} + z_power)^2 sd^2 / delta^2, rounded up.
    """
    z = _z_crit(alpha) + sps.norm.ppf(power)
    return math.ceil(2 * z**2 * sd**2 / delta**2)


def power_means(delta, sd, n, alpha=0.05):
    """Power to detect a true difference `delta` with n users per arm (two-sided, normal)."""
    se = math.sqrt(2 * sd**2 / n)
    z = _z_crit(alpha)
    return float(sps.norm.cdf(delta / se - z) + sps.norm.cdf(-delta / se - z))


def mde_means(n, sd, alpha=0.05, power=0.80):
    """Smallest absolute difference detectable with power `power` and n users per arm.

    The inverse of sample_size_means: (z_{1-alpha/2} + z_power) * sqrt(2 sd^2 / n). Divide by the control mean
    for the relative minimum detectable effect that a plan states.
    """
    z = _z_crit(alpha) + sps.norm.ppf(power)
    return float(z * math.sqrt(2 * sd**2 / n))
