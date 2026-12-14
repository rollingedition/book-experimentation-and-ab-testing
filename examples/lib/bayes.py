"""Posteriors for a rate and for a mean difference, the chance to beat control and the expected loss of a choice, and an
empirical prior for effects from many tests, with the shrinkage it gives each test's own estimate."""
import numpy as np
from scipy import stats as sps

from lib import archives


def beta_posterior(successes, n, a0=1.0, b0=1.0):
    """The Beta posterior (a, b) for a rate after `successes` of `n` users, from a Beta(a0, b0) prior (uniform by default)."""
    return a0 + successes, b0 + n - successes


def beta_draws(post, rng, draws=1_000_000):
    """`draws` samples from a Beta posterior (a, b), from the given Generator."""
    return rng.beta(post[0], post[1], draws)


def chance_to_beat(treatment_draws, control_draws):
    """The posterior probability that the treatment's value is above the control's, from paired posterior draws."""
    return float(np.mean(np.asarray(treatment_draws) > np.asarray(control_draws)))


def expected_loss(treatment_draws, control_draws):
    """The expected shortfall of choosing the treatment: the mean of how far the control is above it, when it is."""
    return float(np.mean(np.maximum(np.asarray(control_draws) - np.asarray(treatment_draws), 0.0)))


def interval(draws, alpha=0.05):
    """The equal-tailed posterior interval (low, high) at level 1 - alpha, from draws."""
    low, high = np.quantile(np.asarray(draws), [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def chance_to_beat_normal(z):
    """The chance to beat control with a flat prior, when the difference's posterior is Normal with z the difference over
    its standard error: Phi(z). Element-wise on an array of z-statistics."""
    return sps.norm.cdf(np.asarray(z, dtype=float))


def fit_normal_prior(effects, ses):
    """The mean and variance of a Normal prior for true effects, by the method of moments from estimates and their SEs.

    The variance is the spread of the estimates less the average sampling variance, floored at zero.
    """
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)
    mu = float(effects.mean())
    tau2 = max(0.0, float(effects.var(ddof=1) - np.mean(ses**2)))
    return mu, tau2


def shrink(effects, ses, mu, tau2):
    """Each estimate's posterior mean under the Normal prior N(mu, tau2): the estimate pulled toward mu by its own SE.

    The weight on the estimate is tau2 / (tau2 + se^2): a noisy estimate is pulled further than a precise one.
    """
    effects = np.asarray(effects, dtype=float)
    ses = np.asarray(ses, dtype=float)
    weight = tau2 / (tau2 + ses**2)
    return mu + weight * (effects - mu)


def upworthy_contrasts(df, p_flag=0.001):
    """One contrast per Upworthy test: the click-through rate of its second arm minus its first, with its SE, and whether
    the test is flagged for an uneven impressions split at p < p_flag.

    The arms are taken by position, not by their results, so the contrasts are not chosen by outcome. Tests with fewer
    than two arms are left out. Rows are sorted by test ID.
    """
    tests = archives._test_table(df)
    first = df[df.arm_index == 0].set_index("test_id")
    second = df[df.arm_index == 1].set_index("test_id")
    ids = sorted(set(first.index) & set(second.index))
    p0 = first.loc[ids, "clicks"] / first.loc[ids, "impressions"]
    p1 = second.loc[ids, "clicks"] / second.loc[ids, "impressions"]
    se = np.sqrt(p0 * (1 - p0) / first.loc[ids, "impressions"] + p1 * (1 - p1) / second.loc[ids, "impressions"])
    flagged = (tests.loc[ids, "p"] < p_flag).to_numpy()
    return {"test_id": np.asarray(ids), "effect": (p1 - p0).to_numpy(), "se": se.to_numpy(), "flagged": flagged}
