"""Looking at a running test more than once: daily A/A and power paths for peeking, planned looks with alpha spent,
always-valid tests (a mixture likelihood ratio and its confidence sequence), and the replay of the ASOS series.

The paths are Normal, with the covariance of users' running totals taken from a simulated arm (a shortcut the chapter
states and checks against full resamples in `resample_z`). Every function takes its randomness as an explicit
Generator; the boundaries draw from a fixed stream of their own, so every example gets the same cut-offs.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from lib import power, world

ALPHA = 0.05
ASOS_LOOKS = (1 / 3, 2 / 3, 1.0)  # the planned looks for an ASOS series, as shares of its final count


def cumulative_model(control, treated):
    """The covariance of users' running totals over the test days, and the control arm's mean running total per day.

    `control` and `treated` are users x days matrices of daily orders. Each arm is centred on its own mean, so the
    covariance is the users' spread around their arm, with the days' covariances included (a user's days are correlated).
    """
    cc = np.cumsum(np.asarray(control, dtype=float), axis=1)
    tc = np.cumsum(np.asarray(treated, dtype=float), axis=1)
    dev = np.vstack([cc - cc.mean(axis=0), tc - tc.mean(axis=0)])
    return dev.T @ dev / (len(dev) - 2), cc.mean(axis=0)


def differences(cov, n, runs, rng, effect=0.0, means=None):
    """Treatment minus control in running orders per user, at each test day, for `runs` tests with n users per arm.

    The days are drawn jointly Normal with covariance 2 cov / n, so each day's difference shares users with the days
    before it. A relative `effect` shifts the mean difference at each day to effect times the control's running mean.
    """
    days = cov.shape[0]
    mean = np.zeros(days) if not effect else effect * np.asarray(means, dtype=float)
    scale = np.linalg.cholesky(2.0 * cov / n)
    return mean + rng.standard_normal((runs, days)) @ scale.T


def standard_errors(cov, n):
    """The standard error of the treatment-minus-control difference at each day, for n users per arm."""
    return np.sqrt(2.0 * np.diag(cov) / n)


def peek_aa(cov, n, runs, rng, effect=0.0, means=None):
    """z-statistics of `runs` tests at each daily look: the difference over its standard error, days in columns."""
    return differences(cov, n, runs, rng, effect, means) / standard_errors(cov, n)


def resample_z(orders, n, runs, rng):
    """z-statistics at each daily look of `runs` full-user A/A tests, n users per arm drawn with replacement.

    Both arms draw from the same pool, the users of one simulated run (its arms pooled), so the true difference is zero,
    as in an A/A test. This is the check on peek_aa's shortcut: it redraws users rather than Normal paths, and uses each
    look's sample variances. `orders` is the pool's users x days matrix of daily orders.
    """
    cum = np.cumsum(np.asarray(orders, dtype=float), axis=1)
    z = np.empty((runs, cum.shape[1]))
    for i in range(runs):
        a = cum[rng.integers(0, len(cum), n)]
        b = cum[rng.integers(0, len(cum), n)]
        se = np.sqrt(a.var(axis=0, ddof=1) / n + b.var(axis=0, ddof=1) / n)
        z[i] = (b.mean(axis=0) - a.mean(axis=0)) / se
    return z


def first_look(flags):
    """The index of the first True in each row of a runs x looks boolean array, or -1 where the row has none."""
    return np.where(flags.any(axis=1), flags.argmax(axis=1), -1)


def spent(info, kind, alpha=ALPHA):
    """The cumulative alpha a spending function allows by each information fraction `info`.

    "obrien-fleming" spends 2 - 2 Phi(z / sqrt t), which is small early and near alpha at the end; "pocock" spends
    alpha ln(1 + (e - 1) t), which spends evenly.
    """
    t = np.asarray(info, dtype=float)
    if kind == "obrien-fleming":
        return 2 * sps.norm.sf(sps.norm.isf(alpha / 2) / np.sqrt(t))
    if kind == "pocock":
        return alpha * np.log(1 + (np.e - 1) * t)
    raise ValueError(f"unknown spending function: {kind!r}")


def brownian_corr(info):
    """The correlation of z-statistics at planned looks with information fractions `info`, under Brownian motion."""
    t = np.asarray(info, dtype=float)
    return np.sqrt(np.minimum.outer(t, t) / np.maximum.outer(t, t))


def look_corr(cov, looks):
    """The correlation of the z-statistics at the planned days `looks` (0-based), from the running-total covariance."""
    sub = cov[np.ix_(looks, looks)]
    d = np.sqrt(np.diag(sub))
    return sub / np.outer(d, d)


def information_fractions(cov, means, looks):
    """Each planned look's share of the information about the effect in the test's last look, in the normal model.

    The information through a day is means' quadratic form in the inverse covariance of the days up to it.
    """
    info = []
    for k in looks:
        m, c = means[: k + 1], cov[: k + 1, : k + 1]
        info.append(m @ np.linalg.solve(c, m))
    info = np.asarray(info)
    return info / info[-1]


def boundaries(corr, info, kind, alpha=ALPHA, draws=400_000):
    """Two-sided critical values for each planned look, so that the chance of a crossing by that look is the alpha
    the spending function allows by its information fraction.

    Each look's value is the bisection root of a simulated null crossing probability, from one fixed set of
    standard Normal draws (correlated by `corr`), so the cut-offs are the same every time and monotone in the search.
    """
    rng = world.stream("sequential/boundaries")
    z = rng.standard_normal((draws, len(info))) @ np.linalg.cholesky(corr).T
    targets = spent(info, kind, alpha)
    cuts = np.empty(len(info))
    crossed = np.zeros(draws, dtype=bool)
    for k in range(len(info)):
        lo, hi = 0.0, 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if np.mean(crossed | (np.abs(z[:, k]) >= mid)) > targets[k]:
                lo = mid
            else:
                hi = mid
        cuts[k] = (lo + hi) / 2
        crossed |= np.abs(z[:, k]) >= cuts[k]
    return cuts


def _gaussian_weights(cov, n, means, k):
    """For the first k+1 days: the weights w = V^-1 means, and the information means' w, with V = 2 cov / n."""
    m = means[: k + 1]
    w = np.linalg.solve(2.0 * cov[: k + 1, : k + 1] / n, m)
    return w, float(m @ w)


def log_mixture_lr(cov, means, n, diffs, tau):
    """The log of the mixture likelihood ratio at each day: the relative effect's N(0, tau^2) mixture against no effect.

    `diffs` are runs x days differences (as from `differences`), and `means` the control's running totals. At day k the
    data are the first k+1 days, and the ratio is exact for that data under the normal model, with the covariance
    taken as known. Its running maximum is the basis of the always-valid p-value.
    """
    out = np.empty(diffs.shape)
    for k in range(diffs.shape[1]):
        w, info = _gaussian_weights(cov, n, means, k)
        score = diffs[:, : k + 1] @ w
        out[:, k] = -0.5 * math.log1p(tau**2 * info) + tau**2 * score**2 / (2 * (1 + tau**2 * info))
    return out


def always_valid_p(logl):
    """The always-valid p-value at each day: the smallest 1/Lambda seen so far, capped at 1 (Ville's inequality)."""
    return np.exp(np.minimum(0.0, -np.maximum.accumulate(logl, axis=1)))


def confidence_sequence(cov, means, n, diffs, tau, alpha=ALPHA):
    """The lower and upper limits, in relative effect, of the always-valid confidence sequence at each day.

    A relative effect lies outside the interval when the mixture test rejects it at level alpha. The centre is the
    generalised least-squares estimate; the half-width depends only on the information, not on the data.
    """
    lows = np.empty(diffs.shape)
    highs = np.empty(diffs.shape)
    for k in range(diffs.shape[1]):
        w, info = _gaussian_weights(cov, n, means, k)
        centre = (diffs[:, : k + 1] @ w) / info
        half = math.sqrt(2 * (1 + tau**2 * info) * (math.log(1 / alpha) + 0.5 * math.log1p(tau**2 * info))
                         / (tau**2 * info**2))
        lows[:, k], highs[:, k] = centre - half, centre + half
    return lows, highs


def mixture_z_boundary(cov, means, n, tau, day):
    """The z-statistic at which the mixture ratio on 1-based `day` reaches 1 / alpha, in the normal model.

    z is the day-k score over its standard deviation, so z = 0 is no difference. The mixture log-ratio depends on the
    data only through z, so the boundary is solved in closed form, and log_mixture_lr at this z equals log(1 / alpha).
    """
    _, info = _gaussian_weights(cov, n, means, day - 1)
    k = tau**2 * info
    return math.sqrt(2 * (1 + k) * (math.log(1 / ALPHA) + 0.5 * math.log1p(k)) / k)


def share_intervals_text(counts, runs):
    """Shares of `runs` repeated tests, one per count, each with its Wilson 95% interval: "52.4% [50.3%, 54.6%], ..."."""
    parts = []
    for count in counts:
        low, high = power.wilson_interval(count, runs)
        parts.append(f"{count / runs:.1%} [{low:.1%}, {high:.1%}]")
    return ", ".join(parts)


def _scalar_checkpoints(s, tau_sd):
    """For one ASOS series in time order: the z-statistic and mixture log-likelihood ratio at each checkpoint, and the
    control count.

    The mixing scale is tau_sd times the control's SD at the first checkpoint, in the metric's own units, so no read
    uses data from a later checkpoint.
    """
    n_c, n_t = s.count_c.to_numpy(float), s.count_t.to_numpy(float)
    diff = s.mean_t.to_numpy(float) - s.mean_c.to_numpy(float)
    var = s.variance_t.to_numpy(float) / n_t + s.variance_c.to_numpy(float) / n_c
    tau2 = tau_sd**2 * float(s.variance_c.iloc[0])
    logl = -0.5 * np.log1p(tau2 / var) + diff**2 * tau2 / (2 * var * (var + tau2))
    return diff / np.sqrt(var), logl, n_c


def asos_series_path(raw, key, tau_sd=0.1):
    """One ASOS series read at each checkpoint: its time since start, its z-statistic and its log mixture ratio.

    `key` is (experiment_id, variant_id, metric_id) as the archive names them. Used for the figure.
    """
    ordered = raw.sort_values(power.SERIES + ["time_since_start"], kind="stable")
    mask = ((ordered.experiment_id == key[0]) & (ordered.variant_id == key[1]) & (ordered.metric_id == key[2]))
    s = ordered[mask]
    z, logl, _ = _scalar_checkpoints(s, tau_sd)
    return s.time_since_start.to_numpy(float), z, logl


def _first_time(flags, time):
    """The time of the first checkpoint that flags, or NaN if none does."""
    return float(time[np.argmax(flags)]) if flags.any() else np.nan


def replay_asos(raw, tau_sd=0.1, alpha=ALPHA):
    """Read every usable ASOS series three ways and once at its end; return (one row per series, counts of skips).

    The three ways read each checkpoint: every checkpoint at a fixed two-sided test (peeking); three planned looks, at
    the checkpoints nearest one third, two thirds and the end of the series' count, with O'Brien-Fleming-type
    boundaries (group-sequential); and an always-valid mixture test at every checkpoint. Each row holds the time since
    start of the first checkpoint that flags (NaN if none). A series is skipped and counted when its treatment count
    falls, when a variance is missing at some checkpoint, or when it has fewer than three distinct planned looks. A
    checkpoint with an empty arm is dropped first.
    """
    cuts = boundaries(brownian_corr(ASOS_LOOKS), ASOS_LOOKS, "obrien-fleming", alpha)
    z_fixed = sps.norm.isf(alpha / 2)
    ordered = raw.sort_values(power.SERIES + ["time_since_start"], kind="stable")
    skipped = {"treatment count falls": 0, "missing variance": 0, "fewer than three looks": 0}
    rows = []
    for key, s in ordered.groupby(power.SERIES, sort=True):
        if (s.count_t.diff() < 0).any():
            skipped["treatment count falls"] += 1
            continue
        if s[["variance_c", "variance_t"]].isna().any().any():
            skipped["missing variance"] += 1
            continue
        s = s[(s.count_c > 0) & (s.count_t > 0)]  # a checkpoint with an empty arm carries no information: dropped
        z, logl, n_c = _scalar_checkpoints(s, tau_sd)
        time = s.time_since_start.to_numpy(float)
        looks = [int(np.argmin(np.abs(n_c / n_c[-1] - f))) for f in ASOS_LOOKS]
        if len(set(looks)) < 3:
            skipped["fewer than three looks"] += 1
            continue
        planned = np.array([abs(z[k]) >= c for k, c in zip(looks, cuts)])
        rows.append({
            "experiment_id": key[0], "variant_id": key[1], "metric_id": key[2], "checkpoints": len(time),
            "peek": _first_time(np.abs(z) >= z_fixed, time),
            "planned": time[looks[int(np.argmax(planned))]] if planned.any() else np.nan,
            "msprt": _first_time(logl >= math.log(1 / alpha), time),
            "end": float(abs(z[-1]) >= z_fixed),
        })
    return pd.DataFrame(rows), skipped


def share_text(count, runs):
    """A count of `runs` repeated tests as the book prints a share: "112 of 2,000 (5.6%, [4.7%, 6.7%])" (Wilson)."""
    low, high = power.wilson_interval(count, runs)
    return f"{count:,} of {runs:,} ({count / runs:.1%}, [{low:.1%}, {high:.1%}])"


def mean_text(values, places=1):
    """The mean of values over repeated tests, with n and a 95% normal interval over the runs."""
    v = np.asarray(values, dtype=float)
    n, mean = len(v), v.mean()
    half = 1.96 * v.std(ddof=1) / math.sqrt(n)
    return f"{mean:.{places}f} (n = {n:,}, 95% interval [{mean - half:.{places}f}, {mean + half:.{places}f}])"


def stopping_day(first, looks, days):
    """The day each test stops, from its first flagged look index (-1 if none), or the last day, `days`, if none."""
    looks = np.asarray(looks)
    return np.where(first >= 0, looks[np.maximum(first, 0)] + 1, days)
