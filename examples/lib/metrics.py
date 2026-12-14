"""Per-user metrics from an observed table, split by arm.

Each function takes a DailyTable of observed user-days (one arm per user, in `table.arm`) and returns one value
per user, or one per arm, summed over the table's days.
"""
import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from scipy import stats as sps

from lib import stats


def orders_per_user(table, arms):
    """Completed orders per user, summed over the table's days, for each arm in `arms`.

    Returns a dict from arm name to an array with one value per user in that arm, in user-ID order. Cancelled
    orders are not counted (plan 3.3).
    """
    totals = table.orders.sum(axis=1)
    labels = np.asarray(table.arm)
    missing = set(arms) - set(labels.tolist())
    if missing:
        raise ValueError(f"no users in arm(s): {sorted(missing)}")
    return {arm: totals[labels == arm] for arm in arms}


# ---------------------------------------------------------------------------------------------------------------
# Chapter 5: metrics as code, ratio metrics, the delta method, the bootstrap check, and capping.
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class MetricSpec:
    """A metric as one definition in code (plan 5.5): its kind, the table columns it sums, and its unit.

    `kind` is "mean" (a per-user mean: no denominator), "ratio" (a sum over a sum) or "rate" (the share of users
    whose total over the window is positive). Every kind is a ratio of per-user sums, so one estimator serves all.
    """

    name: str
    kind: str
    numerator: str
    denominator: Optional[str] = None
    unit: str = ""


METRICS = {spec.name: spec for spec in (
    MetricSpec("basket_cents_per_order", "ratio", "cents", "orders", "cents per order"),
    MetricSpec("cancellation_rate", "ratio", "cancelled", "placed", "share of placed orders"),
    MetricSpec("delivery_minutes_per_order", "ratio", "minutes", "orders", "minutes per order"),
    MetricSpec("orders_per_session", "ratio", "orders", "sessions", "orders per session"),
    MetricSpec("orders_per_user", "mean", "orders", None, "orders per user"),
    MetricSpec("revenue_cents_per_user", "mean", "cents", None, "cents per user"),
    MetricSpec("sessions_per_user", "mean", "sessions", None, "sessions per user"),
    MetricSpec("users_ordering", "rate", "orders", None, "share of users"),
)}


def user_sums(table, column, arms):
    """Per-user sums of one DailyTable column over the table's days, for each arm (one value per user, in row order).

    `column` is a DailyTable field name, such as "orders" or "cents". Days are whatever the table holds, so the
    caller drops the history days first.
    """
    totals = np.asarray(getattr(table, column), dtype=float).sum(axis=1)
    labels = np.asarray(table.arm)
    missing = set(arms) - set(labels.tolist())
    if missing:
        raise ValueError(f"no users in arm(s): {sorted(missing)}")
    return {arm: totals[labels == arm] for arm in arms}


def metric_sums(table, spec, arms):
    """The per-user numerator and denominator of a MetricSpec, as two dicts from arm to array.

    A mean's denominator is one per user; a rate's numerator is 1 for a user with any positive total, else 0.
    Then the metric for an arm is its numerator's sum over its denominator's sum.
    """
    num = user_sums(table, spec.numerator, arms)
    if spec.kind == "rate":
        num = {arm: (values > 0).astype(float) for arm, values in num.items()}
    if spec.denominator is None:
        den = {arm: np.ones(len(values)) for arm, values in num.items()}
    else:
        den = user_sums(table, spec.denominator, arms)
    return num, den


def _arm_ratio(num, den):
    """One arm's ratio of sums and the delta-method variance of that ratio.

    With R = sum(num) / sum(den), the linearised residual per user is num - R x den, which has mean zero, so
    Var(R) is about var(residual) / (n x mean(den)^2).
    """
    n = len(num)
    ratio = num.sum() / den.sum()
    residual = num - ratio * den
    return float(ratio), float(residual.var(ddof=1) / (n * den.mean() ** 2))


def delta_se(num, den, arms):
    """Standard error of arm[1]'s ratio minus arm[0]'s, by the delta method (the two arms are independent)."""
    _, va = _arm_ratio(np.asarray(num[arms[0]], float), np.asarray(den[arms[0]], float))
    _, vb = _arm_ratio(np.asarray(num[arms[1]], float), np.asarray(den[arms[1]], float))
    return math.sqrt(va + vb)


def ratio(num, den, arms, alpha=0.05):
    """The ratio metric's difference, arm[1] minus arm[0], with a delta-method normal interval at 1 - alpha.

    `num` and `den` are dicts from arm name to per-user arrays (see `metric_sums`). Returns a stats.Estimate, so
    its fields read like the difference of two means.
    """
    ra, va = _arm_ratio(np.asarray(num[arms[0]], float), np.asarray(den[arms[0]], float))
    rb, vb = _arm_ratio(np.asarray(num[arms[1]], float), np.asarray(den[arms[1]], float))
    diff = rb - ra
    se = math.sqrt(va + vb)
    z = sps.norm.ppf(1 - alpha / 2)
    p = 2 * sps.norm.sf(abs(diff / se))
    return stats.Estimate(float(diff), se, float(diff - z * se), float(diff + z * se), float(p),
                          len(num[arms[0]]), len(num[arms[1]]))


def bootstrap_ci(values, stat, rng, n_resamples=2000, alpha=0.05, batch=50):
    """Percentile bootstrap interval at 1 - alpha, resampling users with replacement, one arm at a time.

    `values` is a tuple with one 2-D array per arm, a row per user and a column per summed quantity (numerator
    and denominator, say). Each resample's column sums come to `stat(*sums)` as one (batch, columns) array per
    arm, and `stat` returns one statistic per resample. `batch` bounds memory; the draws come only from `rng`.
    Returns (low, high). This is the by-hand check, a percentile bootstrap. scipy's default BCa interval is a
    different interval, so the check compares like with like by using scipy's percentile method.
    """
    arrays = [np.asarray(v, dtype=float).reshape(len(v), -1) for v in values]
    draws = []
    for start in range(0, n_resamples, batch):
        size = min(batch, n_resamples - start)
        sums = []
        for arr in arrays:
            index = rng.integers(0, len(arr), size=(size, len(arr)))
            sums.append(arr[index].sum(axis=1))
        draws.append(np.asarray(stat(*sums), dtype=float))
    low, high = np.quantile(np.concatenate(draws), [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def cap_threshold(history_values, q=0.99):
    """A whole-cent cap: the q quantile of history values, rounded up. Uses history only, never test data (plan 5.5).

    `history_values` are values from before the test starts, such as each user's 28-day basket cents.
    """
    return int(math.ceil(np.quantile(np.asarray(history_values, dtype=float), q)))


def cap(values, threshold):
    """Values with every value above `threshold` set to it. Values at or below the threshold are unchanged."""
    return np.minimum(np.asarray(values, dtype=float), threshold)


def window(table, mask):
    """The table with only the days where `mask` (one boolean per day) is true, for example `table.days >= 0`.

    Every per-day column is cut the same way, so the history days can't leak into a test's sums.
    """
    mask = np.asarray(mask, dtype=bool)
    days = {f: getattr(table, f)[:, mask] for f in ("placed", "cancelled", "orders", "sessions", "cents", "minutes",
                                                    "hour")}
    return replace(table, days=table.days[mask], **days)


def random_user_splits(n_users, splits, rng, chunk=100):
    """Yield one boolean array per A/A split: True for each user placed in the treatment arm, by a seeded draw.

    Each user's arm is a fair coin, drawn independently of the other users and of their behaviour, which is all an
    A/A split needs. The hash does the same job in production; a seeded draw from the example's named stream makes
    the splits fast and the same on every run. Draws are made `chunk` splits at a time to keep memory small.
    """
    done = 0
    while done < splits:
        size = min(chunk, splits - done)
        for row in rng.random((size, n_users)) < 0.5:
            yield row
        done += size


def potential_difference(control, treated, threshold=None):
    """Each user's cents under treatment minus under control, summed over the tables' days, one value per user.

    `control` and `treated` are one arm's potential-outcome tables for the same users in the same rows, as the
    simulator's run.tables are, so each row is one user under both arms. With `threshold`, each user-day is capped
    first, as `cap` does to observed data. The mean over users is the realised effect on those users.
    """
    if not np.array_equal(control.uidx, treated.uidx):
        raise ValueError("the two tables must hold the same users in the same rows")
    a = np.asarray(control.cents, dtype=float)
    b = np.asarray(treated.cents, dtype=float)
    if threshold is not None:
        a, b = cap(a, threshold), cap(b, threshold)
    return (b - a).sum(axis=1)


def session_test(order_count, session_count, mask_c, mask_t):
    """The per-session z-test from per-user sums: sessions are the units, each flagged if it holds an order.

    A flag is 0 or 1, so the arm's sum of flags is its order count, and the variance is p(1 - p) with the
    sample correction, as stats.difference uses. Returns (p, se): the two-sided p-value and the standard error of
    the difference in order flags per session, arm minus control.
    """
    n_c, n_t = session_count[mask_c].sum(), session_count[mask_t].sum()
    p_c, p_t = order_count[mask_c].sum() / n_c, order_count[mask_t].sum() / n_t
    var_c = p_c * (1 - p_c) * n_c / (n_c - 1)
    var_t = p_t * (1 - p_t) * n_t / (n_t - 1)
    se = np.sqrt(var_c / n_c + var_t / n_t)
    z = (p_t - p_c) / se
    return 2 * sps.norm.sf(abs(z)), float(se)
