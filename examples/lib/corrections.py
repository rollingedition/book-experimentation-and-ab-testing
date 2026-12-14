"""Multiple-comparison corrections, and the twenty-metric readout (chapter 8).

The corrections take p-values with the tests on the last axis, so one call adjusts one readout or a whole batch of
resampled readouts. The readout is one simulated test read on twenty metrics: the eight in `metrics.METRICS`, ten
count metrics drawn from each user's own activity (no planted effect), and two metrics with planted effects.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy import stats as sps

from lib import assign, metrics, power, world
from lib.metrics import MetricSpec

EXPERIMENT = "twenty-metric-readout"
SALT = "twenty-metric-readout"
ARMS = ("control", "treatment")
SHARES = (0.5, 0.5)
POPULATION = 40_000
DAYS = 14
PLANTED = {"notifications_opened_per_user": 1.06, "favourites_added_per_user": 1.05}  # multipliers, treatment only


# ---------------------------------------------------------------------------------------------------------------
# Corrections: each takes p-values with the tests on the last axis and returns adjusted p-values (or levels).
# ---------------------------------------------------------------------------------------------------------------

def bonferroni(p):
    """Each p-value times the number of tests in its row, capped at 1."""
    p = np.asarray(p, dtype=float)
    return np.minimum(p * p.shape[-1], 1.0)


def holm(p):
    """Holm's step-down adjusted p-values: the running maximum, in rank order, of (m - rank + 1) x p."""
    p = np.asarray(p, dtype=float)
    m = p.shape[-1]
    order = np.argsort(p, axis=-1, kind="stable")
    scaled = (m - np.arange(m)) * np.take_along_axis(p, order, axis=-1)
    adjusted = np.minimum(np.maximum.accumulate(scaled, axis=-1), 1.0)
    out = np.empty_like(adjusted)
    np.put_along_axis(out, order, adjusted, axis=-1)
    return out


def benjamini_hochberg(p):
    """Benjamini-Hochberg adjusted p-values (the false discovery rate): the running minimum from the largest p-value
    down of (m / rank) x p."""
    p = np.asarray(p, dtype=float)
    m = p.shape[-1]
    order = np.argsort(p, axis=-1, kind="stable")
    scaled = (m / np.arange(1, m + 1)) * np.take_along_axis(p, order, axis=-1)
    adjusted = np.minimum(np.minimum.accumulate(scaled[..., ::-1], axis=-1)[..., ::-1], 1.0)
    out = np.empty_like(adjusted)
    np.put_along_axis(out, order, adjusted, axis=-1)
    return out


def reject(p, method, alpha=0.05):
    """True where a test is significant after the named correction: "none", "bonferroni", "holm" or "bh"."""
    adjust = {"none": lambda x: np.asarray(x, dtype=float), "bonferroni": bonferroni, "holm": holm,
              "bh": benjamini_hochberg}[method]
    return adjust(p) <= alpha


def bonferroni_interval(diff, se, m, alpha=0.05):
    """The interval for each of m differences at coverage 1 - alpha / m, as (low, high): diff plus or minus z x se,
    with z at the two-sided level 1 - alpha / m. Together the m intervals cover every true difference at least
    1 - alpha of the time. Its decision is Bonferroni's, so it can contain zero where Holm's adjusted p-value is under
    alpha: a test reports both."""
    z = sps.norm.ppf(1 - alpha / (2 * m))
    diff = np.asarray(diff, dtype=float)
    se = np.asarray(se, dtype=float)
    return diff - z * se, diff + z * se


def decision_rule(primary_diff, primary_clear, guardrails_pass):
    """The plan's decision rule for reorder-button, as written: ship if the primary's interval is above zero and every
    guardrail is within its margin; iterate if the primary is positive but its interval includes zero; stop otherwise.
    A clear primary with a failed guardrail is neither case, so it falls to stop."""
    if primary_clear and all(guardrails_pass):
        return "ship"
    elif primary_diff > 0 and not primary_clear:
        return "iterate"
    return "stop"


# ---------------------------------------------------------------------------------------------------------------
# The twenty-metric readout
# ---------------------------------------------------------------------------------------------------------------

_COUNTS = (
    MetricSpec("orders_placed_per_user", "mean", "placed", None, "orders per user"),
    MetricSpec("app_opens_per_user", "mean", "app_opens", None, "opens per user"),
    MetricSpec("search_sessions_per_user", "mean", "search_sessions", None, "sessions per user"),
    MetricSpec("checkout_starts_per_user", "mean", "checkout_starts", None, "checkouts per user"),
    MetricSpec("checkout_completion_rate", "ratio", "orders", "checkout_starts", "share of checkouts"),
    MetricSpec("office_orders_share", "ratio", "office_orders", "orders", "share of orders"),
    MetricSpec("large_orders_share", "ratio", "large_orders", "orders", "share of orders"),
    MetricSpec("coupon_redemptions_per_user", "mean", "coupon_redemptions", None, "redemptions per user"),
    MetricSpec("promo_views_per_user", "mean", "promo_views", None, "views per user"),
    MetricSpec("support_contacts_per_user", "mean", "support_contacts", None, "contacts per user"),
)
_PLANTED = (
    MetricSpec("notifications_opened_per_user", "mean", "notifications_opened", None, "opens per user"),
    MetricSpec("favourites_added_per_user", "mean", "favourites_added", None, "additions per user"),
)
# The twenty, in the order the readout reports them: the eight of metrics.METRICS, the ten counts, the two planted.
SPECS = tuple(metrics.METRICS.values()) + _COUNTS + _PLANTED
NAMES = tuple(spec.name for spec in SPECS)
PLANTED_NAMES = tuple(spec.name for spec in _PLANTED)


@dataclass(frozen=True)
class Readout:
    """One simulated test read on the twenty metrics. `num[arm]` and `den[arm]` are (users in arm, 20) arrays of each
    user's numerator and denominator for each metric, in `NAMES` order; `estimates` are the per-metric estimates."""

    arms: tuple
    num: dict
    den: dict
    labels: np.ndarray


def _draw_counts(cols, users, labels, rng):
    """Fill cols with the count columns, drawn from each user's own activity. Draw order is fixed by the code."""
    s, o = cols["sessions"], cols["orders"]
    cols["app_opens"] = rng.poisson(0.5 * s)
    cols["search_sessions"] = rng.poisson(0.35 * s)
    cols["checkout_starts"] = o + rng.poisson(0.25 * s)     # every completed order was a checkout
    cols["office_orders"] = rng.binomial(o, 0.10)           # each completed order is an office order with p = 0.10
    # A large order is one over 10,000 cents: the user's lognormal basket (world's sigma) beyond that, every
    # office order (its basket is at least 20,000 cents) counted as large.
    p_large = sps.norm.sf((math.log(10_000) - users.basket_mu) / world.BASKET_SIGMA)
    cols["large_orders"] = rng.binomial(o, np.where(users.is_office, 1.0, p_large))
    cols["coupon_redemptions"] = rng.poisson(0.15 * o)
    cols["promo_views"] = rng.poisson(0.6 * s)
    cols["support_contacts"] = rng.poisson(0.02 * s)
    treated_mult = np.where(labels == "treatment", PLANTED["notifications_opened_per_user"], 1.0)
    cols["notifications_opened"] = rng.poisson(0.30 * s * treated_mult)
    treated_mult = np.where(labels == "treatment", PLANTED["favourites_added_per_user"], 1.0)
    cols["favourites_added"] = rng.poisson(0.12 * s * treated_mult)


def _num_den(cols, spec):
    """One metric's per-user numerator and denominator over all users, as metrics.metric_sums defines them."""
    num = cols[spec.numerator].astype(float)
    if spec.kind == "rate":
        num = (num > 0).astype(float)
    den = np.ones_like(num) if spec.denominator is None else cols[spec.denominator].astype(float)
    return num, den


def twenty_metric_readout(rng):
    """Simulate one test of 40,000 users over 14 days and read it on the twenty metrics.

    The population is drawn from the eligible users (those with a session in the 28-day history), on the
    experiment's own stream; the arms are assigned by the hash. Only the test days are simulated: the readout needs
    no history. Counts are drawn from `rng`, the caller's stream, so the same stream gives the same readout.
    """
    rows = np.sort(world.stream(f"exp/{EXPERIMENT}/population").choice(world._eligible_rows(), size=POPULATION,
                                                                        replace=False))
    users = world.make_users().take(rows)
    labels = assign.assign_arms(users.ids, SALT, ARMS, SHARES)
    table = world.simulate(users, np.arange(DAYS))["baseline"]
    cols = {f: np.asarray(getattr(table, f)).sum(axis=1)  # integer counts, so binomial draws take them
            for f in ("orders", "placed", "cancelled", "sessions", "cents", "minutes")}
    _draw_counts(cols, users, labels, rng)
    columns = [_num_den(cols, spec) for spec in SPECS]
    num_all = np.column_stack([c[0] for c in columns])
    den_all = np.column_stack([c[1] for c in columns])
    num = {arm: num_all[labels == arm] for arm in ARMS}
    den = {arm: den_all[labels == arm] for arm in ARMS}
    return Readout(ARMS, num, den, labels)


def readout_estimates(readout):
    """The twenty estimates (treatment minus control, delta-method intervals), in `NAMES` order, from metrics.ratio."""
    out = []
    for j in range(len(SPECS)):
        num = {arm: readout.num[arm][:, j] for arm in readout.arms}
        den = {arm: readout.den[arm][:, j] for arm in readout.arms}
        out.append(metrics.ratio(num, den, readout.arms))
    return out


def _resample_arm(num, den, runs, rng, chunk):
    """Each run's ratio and delta-method variance for one arm, from users drawn with replacement.

    A resample is a count per user (a multinomial draw of the arm's size). Its sums come from one matrix product, and
    the variance is metrics._arm_ratio's formula on the resampled sums: the residual's sum of squares is
    sum(w num^2) - 2R sum(w num den) + R^2 sum(w den^2).
    """
    n, j = num.shape
    feats = np.concatenate([num, den, num * num, num * den, den * den], axis=1)
    ratio = np.empty((runs, j))
    var = np.empty((runs, j))
    for start in range(0, runs, chunk):
        size = min(chunk, runs - start)
        draws = rng.integers(0, n, size=(size, n)) + (np.arange(size) * n)[:, None]
        counts = np.bincount(draws.ravel(), minlength=size * n).reshape(size, n).astype(float)
        sums = counts @ feats
        s_num, s_den, s_nn, s_nd, s_dd = (sums[:, k * j:(k + 1) * j] for k in range(5))
        r = s_num / s_den
        ss = s_nn - 2 * r * s_nd + r * r * s_dd
        ratio[start:start + size] = r
        var[start:start + size] = ss / (n - 1) / (n * (s_den / n) ** 2)
    return ratio, var


def resampled_p_values(readout, runs, rng, chunk=50):
    """P-values for treatment minus control on each metric, over `runs` resampled tests: shape (runs, 20).

    Each test draws every user of each arm with replacement, from the one simulated readout (chapter 4's
    simulated-tests method at the full arm size); nothing is simulated again. A null metric's resampled difference is
    centred on the run's own difference, so that metric is null in every test. Without that centring, each resampled
    difference would scatter around this run's own chance difference instead of zero, so a null metric that came out
    near significance here would come out significant in many resamples, and the shares would measure this run's
    chance differences, not false wins. A planted metric is not shifted: its effect is real, so its resamples centre
    on it.
    """
    control, treatment = readout.arms
    ra, va = _resample_arm(readout.num[control], readout.den[control], runs, rng, chunk)
    rb, vb = _resample_arm(readout.num[treatment], readout.den[treatment], runs, rng, chunk)
    observed = (readout.num[treatment].sum(axis=0) / readout.den[treatment].sum(axis=0)
                - readout.num[control].sum(axis=0) / readout.den[control].sum(axis=0))
    null = np.array([name not in PLANTED_NAMES for name in NAMES])
    z = ((rb - ra) - observed * null) / np.sqrt(va + vb)
    return 2 * sps.norm.sf(np.abs(z))


def planted_truths():
    """The planted relative effects, from the multipliers this module draws with, as {name: relative effect}."""
    return {name: mult - 1.0 for name, mult in PLANTED.items()}


def mean_interval(values):
    """The mean of repeated runs with a 95% normal interval over the runs, as (mean, low, high)."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    half = sps.norm.ppf(0.975) * values.std(ddof=1) / math.sqrt(len(values))
    return float(mean), float(mean - half), float(mean + half)


def split_check(labels, arms, shares):
    """Print the split check (SRM) line for one run's assigned arms, with the arm counts, and assert the book's line.

    Returns the counts in `arms` order. The line is chapter 3's: p to three decimals, or "< 0.001" below the line.
    """
    labels = np.asarray(labels)
    counts = [int((labels == arm).sum()) for arm in arms]
    _, p = assign.srm_chi_square(counts, shares)
    print("users per arm: " + ", ".join(f"{arm} {n:,}" for arm, n in zip(arms, counts)))
    print(f"split check (SRM), p: {p:.3f}" if p >= 0.001 else "split check (SRM), p: < 0.001")
    assert p >= 0.001
    return counts


def share_line(label, hits):
    """One share over repeated runs as the book prints it: count, runs, share and its 95% Wilson interval."""
    hits = np.asarray(hits, dtype=bool)
    k, runs = int(hits.sum()), len(hits)
    low, high = power.wilson_interval(k, runs)
    return f"{label}: {k} of {runs} ({k / runs:.1%}, [{low:.1%}, {high:.1%}])"

