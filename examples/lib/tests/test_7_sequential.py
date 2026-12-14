"""Chapter 7's lib additions: the spending functions and simulated boundaries hold their alpha, the mixture ratio is a
martingale under no effect and inverts to its confidence sequence, the full-user check agrees with the Normal shortcut,
the ASOS replay accounts for all 396 series, and the Bayesian pieces read as their definitions say."""
import lib  # noqa: F401
import math

import numpy as np
from scipy import stats as sps

from lib import bayes, power, sequential as sq, world


def _aa_run():
    """The aa-split run's covariance and control means, as the examples build them."""
    run = world.run_experiment("aa-split")
    test = run.days >= 0
    orders = run.observed.orders[:, test].astype(float)
    return sq.cumulative_model(orders[run.labels == "control"], orders[run.labels == "treatment"]), orders


def test_spending_functions_spend_all_alpha_at_the_end():
    """Both spending functions reach alpha at information fraction 1, and spend less than alpha before it."""
    for kind in ("obrien-fleming", "pocock"):
        assert math.isclose(float(sq.spent(1.0, kind)), 0.05, rel_tol=1e-12)
        assert float(sq.spent(0.5, kind)) < 0.05


def test_boundaries_hold_the_spent_alpha_on_fresh_draws():
    """Simulated boundaries give the crossing chance they were fitted to, on draws they were not fitted to."""
    info = np.array([1 / 3, 2 / 3, 1.0])
    corr = sq.brownian_corr(info)
    for kind in ("obrien-fleming", "pocock"):
        cuts = sq.boundaries(corr, info, kind)
        z = np.random.default_rng(12345).standard_normal((200_000, 3)) @ np.linalg.cholesky(corr).T
        crossing = (np.abs(z) >= cuts).any(axis=1)
        share = crossing.mean()
        se = math.sqrt(0.05 * 0.95 / len(z))
        assert abs(share - 0.05) < 4 * se, (kind, share)
        assert np.all(np.diff(cuts) < 0) if kind == "obrien-fleming" else np.ptp(cuts) < 0.3


def test_boundaries_are_near_the_known_shapes():
    """Equal information, three looks: O'Brien-Fleming-type boundaries fall from early to late, and Pocock-type stay near
    2.3 (the classical constant for three equal looks is 2.29)."""
    info = np.array([1 / 3, 2 / 3, 1.0])
    obf = sq.boundaries(sq.brownian_corr(info), info, "obrien-fleming")
    pocock = sq.boundaries(sq.brownian_corr(info), info, "pocock")
    assert 3.0 < obf[0] < 3.6 and 2.2 < obf[1] < 2.6 and 1.9 < obf[2] < 2.1
    assert np.all(np.abs(pocock - 2.29) < 0.1)


def test_mixture_ratio_matches_direct_integration_over_the_effect():
    """The closed-form mixture ratio equals the integral of the Normal likelihood ratio over a N(0, tau^2) effect, by
    quadrature at each day of a few simulated tests."""
    (cov, means), _ = _aa_run()
    n, tau = 20_000, 0.05
    diffs = sq.differences(cov, n, 3, np.random.default_rng(9), effect=0.02, means=means)
    closed = np.exp(sq.log_mixture_lr(cov, means, n, diffs, tau))
    grid = np.linspace(-6 * tau, 6 * tau, 4001)
    for row in range(len(diffs)):
        for day in (0, 6, 13):
            v = 2 * cov[: day + 1, : day + 1] / n
            d = diffs[row, : day + 1]
            m = means[: day + 1]
            inv = np.linalg.inv(v)
            # log of the likelihood ratio f_theta(d) / f_0(d) for each theta on the grid
            logr = grid * (m @ inv @ d) - 0.5 * grid**2 * (m @ inv @ m)
            weight = sps.norm.pdf(grid, scale=tau)
            integral = np.trapezoid(np.exp(logr) * weight, grid)
            assert math.isclose(closed[row, day], integral, rel_tol=1e-3), (row, day, closed[row, day], integral)


def test_confidence_sequence_is_where_the_mixture_test_stops_rejecting():
    """At each day, the confidence sequence's limits are the effects whose mixture ratio is exactly 1/alpha."""
    (cov, means), _ = _aa_run()
    n, tau = 20_000, 0.05
    diffs = sq.differences(cov, n, 5, np.random.default_rng(3), effect=0.03, means=means)
    lows, highs = sq.confidence_sequence(cov, means, n, diffs, tau)
    for theta in (lows[0, -1], highs[0, -1]):
        shifted = diffs[:1] - theta * means
        logl = sq.log_mixture_lr(cov, means, n, shifted, tau)[0, -1]
        assert math.isclose(logl, math.log(1 / 0.05), abs_tol=1e-9)


def test_always_valid_p_is_the_running_minimum_of_one_over_the_ratio():
    """The always-valid p-value never increases over the days, and is capped at 1."""
    logl = np.array([[-1.0, 2.0, 0.5, 4.0], [0.0, -2.0, -3.0, -1.0]])
    p = sq.always_valid_p(logl)
    assert np.all(np.diff(p, axis=1) <= 0)
    assert np.all(p <= 1)
    assert math.isclose(p[0, 1], math.exp(-2.0))


def test_full_user_check_agrees_with_the_normal_shortcut():
    """The Normal paths' final-look false-win share lies inside the 200-resample check's Wilson interval (as peeking-aa
    asserts), and both are near 5%."""
    (cov, _), orders = _aa_run()
    z_normal = sq.peek_aa(cov, 20_000, 2_000, np.random.default_rng(11))
    z_check = sq.resample_z(orders, 20_000, 200, np.random.default_rng(12))
    share = float(np.mean(np.abs(z_normal[:, -1]) >= 1.96))
    low, high = power.wilson_interval(int(np.sum(np.abs(z_check[:, -1]) >= 1.96)), 200)
    assert low <= share <= high
    assert 0.035 < share < 0.06


def test_shortcut_variance_includes_the_days_correlation():
    """The 14-day variance is well above the sum of the daily variances, because a user's days are correlated: the
    covariance is not diagonal, and the Normal paths must keep that."""
    (cov, _), _ = _aa_run()
    assert cov.sum() > 1.5 * np.trace(cov)


def test_share_text_is_count_runs_share_and_wilson_interval():
    """The printed share is the count of the runs, the share to one decimal and the Wilson interval."""
    text = sq.share_text(112, 2000)
    assert text.startswith("112 of 2,000 (5.6%, [")
    low, high = power.wilson_interval(112, 2000)
    assert f"[{low:.1%}, {high:.1%}])" in text


def test_replay_accounts_for_every_series():
    """Every ASOS series is used or skipped, the 8 with falling treatment counts among the skips, and each used series
    flags at a checkpoint it has."""
    raw = power.load_asos()
    rows, skipped = sq.replay_asos(raw)
    assert len(rows) + sum(skipped.values()) == len(power.asos_final(raw)) == 396
    assert skipped["treatment count falls"] == 8
    assert np.all(rows.checkpoints >= 3)
    flagged = rows.peek.dropna()
    assert set(flagged.unique()) <= set(raw.time_since_start.unique())


def test_mixture_flags_no_more_series_than_peeking():
    """The always-valid rule is more conservative than peeking at a fixed test, so it flags no more series."""
    rows, _ = sq.replay_asos(power.load_asos())
    assert rows.msprt.notna().sum() <= rows.peek.notna().sum()


def test_shrink_moves_noisy_estimates_further():
    """Shrinkage weight is tau2 / (tau2 + se^2): with a large SE the estimate sits near the prior mean, with a small one
    it stays close to its own value."""
    shrunk = bayes.shrink([0.10, 0.10], [0.001, 0.1], mu=0.0, tau2=0.01)
    assert abs(shrunk[0] - 0.10) < 0.01
    assert math.isclose(shrunk[1], 0.5 * 0.10)  # weight 0.01 / (0.01 + 0.01) = 1/2


def test_fit_normal_prior_floors_the_spread_at_zero():
    """A set of estimates no more spread than their SEs gives a prior variance of zero."""
    effects = 0.02 + 0.005 * np.tile([-1.0, 1.0], 2500)  # spread 0.005, below the SE of 0.01
    mu, tau2 = bayes.fit_normal_prior(effects, np.full(5000, 0.01))
    assert tau2 == 0.0
    assert math.isclose(mu, 0.02)


def test_chance_and_loss_from_draws():
    """Chance to beat control is the share of draws above; with the treatment always higher, expected loss is zero."""
    treated = np.array([0.3, 0.5, 0.7])
    control = np.array([0.1, 0.6, 0.2])
    assert math.isclose(bayes.chance_to_beat(treated, control), 2 / 3)
    assert bayes.expected_loss(treated, np.zeros(3)) == 0.0


def test_beta_posterior_of_a_uniform_prior():
    """With a uniform prior the Beta posterior is Beta(1 + successes, 1 + failures), with mean (1 + s) / (2 + n)."""
    a, b = bayes.beta_posterior(312, 1000)
    assert (a, b) == (313, 689)
    assert math.isclose(a / (a + b), 313 / 1002)


def test_chance_to_beat_normal_is_the_normal_cdf():
    """A z-statistic of 1.645 gives a chance of about 95%, the one-sided 5% point."""
    assert math.isclose(float(bayes.chance_to_beat_normal(1.6448536)), 0.95, rel_tol=1e-6)
    assert math.isclose(float(bayes.chance_to_beat_normal(0.0)), 0.5)
    assert math.isclose(float(bayes.chance_to_beat_normal(1.0)), sps.norm.cdf(1.0))


def test_mixture_z_boundary_is_where_the_ratio_reaches_one_over_alpha():
    """At the z returned by mixture_z_boundary, the mixture ratio on that day equals log(1 / alpha), by the same
    log_mixture_lr the examples use; the z is in standard units, so the difference is z times the day's SD."""
    (cov, means), _ = _aa_run()
    n, tau, day = 25_000, 0.05, 14
    z = sq.mixture_z_boundary(cov, means, n, tau, day)
    _, info = sq._gaussian_weights(cov, n, means, day - 1)
    v = 2.0 * cov[:day, :day] / n
    w = np.linalg.solve(v, means[:day])
    diffs = np.zeros((1, cov.shape[0]))
    diffs[0, :day] = z / math.sqrt(info) * (v @ w)  # its score w @ diffs is z * sqrt(info)
    logl = sq.log_mixture_lr(cov, means, n, diffs, tau)[0, day - 1]
    assert abs(logl - np.log(20.0)) < 1e-9


def test_share_intervals_text_gives_each_share_and_its_wilson_interval():
    text = sq.share_intervals_text([112], 2000)
    low, high = power.wilson_interval(112, 2000)
    assert text == f"5.6% [{low:.1%}, {high:.1%}]"
