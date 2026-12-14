"""Chapter 9's shared code: time since exposure, relative effects, the split gate, clusters and switchbacks.

Loops over runs, truths and formats for the chapter 9 examples. The per-day truths read world's private expected-value
helpers (`_expected`, `_arms_for`): the simulator has no public per-day truth, and every such line is labelled as truth.
"""
from typing import NamedTuple

import numpy as np
from scipy import stats as sps

from lib import assign, power, stats, world

LINE = 0.001  # the book's SRM line (chapter 3)


class Relative(NamedTuple):
    """A relative effect of arm b over arm a: the estimate, its 95% interval, the p-value and the two arm sizes."""

    rel: float
    low: float
    high: float
    p: float
    n_a: int
    n_b: int


def relative(a, b, alpha=0.05):
    """Arm b against arm a as a share of a's mean: the difference from stats.difference, scaled by a's mean."""
    est = stats.difference(a, b, alpha)
    base = float(np.mean(a))
    return Relative(est.diff / base, est.low / base, est.high / base, est.p, est.n_a, est.n_b)


def p_text(p):
    """The p-value as the book prints it: three decimals, or "< 0.001" below the line."""
    return f"{p:.3f}" if p >= LINE else "< 0.001"


def pct(x):
    """A signed percent with one decimal, as the style sheet prints relative effects."""
    return f"{100 * x:+.1f}%"


def relative_text(r):
    """One relative estimate with its interval and the two arm sizes, on one line."""
    return (f"{pct(r.rel)} (95% interval [{pct(r.low)}, {pct(r.high)}]), "
            f"n = {r.n_a:,} and {r.n_b:,}")


def share_text(count, runs):
    """A share of repeated runs with its 95% Wilson interval: count, runs and the share, as the book prints it."""
    low, high = power.wilson_interval(count, runs)
    return (f"{count:,} of {runs:,} ({100 * count / runs:.1f}%, "
            f"[{100 * low:.1f}%, {100 * high:.1f}%])")


def split_gate(labels, arms, shares):
    """Print the split check (SRM) line for the assigned counts and assert the split is not broken (chapter 3)."""
    counts = [int((labels == arm).sum()) for arm in arms]
    _, p = assign.srm_chi_square(counts, shares)
    print(f"split check (SRM), p: {p_text(p)}")
    assert p >= LINE, "the split is broken: fix the assignment before reading any estimate"
    return p


def at_offsets(by_day, days, first, offsets):
    """(users, offsets): each user's value on the day `offset` days after their first exposure.

    `by_day` is a (days, users) array over the day numbers `days`; the offsets must fall inside it.
    """
    rows = first[:, None] + np.asarray(offsets)[None, :] - days[0]
    return by_day[rows, np.arange(len(first))[:, None]]


def in_window(by_day, days, first, start, length):
    """Each user's sum over the `length` days from `start` days after their first exposure, as one value per user."""
    since = days[:, None] - first[None, :]
    keep = (since >= start) & (since < start + length)
    return (by_day * keep).sum(axis=0)


def expected_by_day(experiment, users, first, days):
    """Expected completed orders per user on each day, under each arm: {arm name: (days, users) array}. Truth only.

    Uses world's private `_expected` and `_arms_for`, one day at a time, with the baseline loads that every planted
    experiment shares (the same expectations as world.expected_means).
    """
    spec = world.EXPERIMENTS[experiment]
    arms = {a.name: a for a in world._arms_for(experiment, users, np.asarray(days), first)}
    out = {}
    for arm in spec.arms:
        out[arm] = np.stack([world._expected(users, np.array([d]), arms[arm])["completed"] for d in days])
    return out


def truth_relative(control, treated):
    """The relative effect of two per-user expected values, as a ratio of their means over the same users. Truth only."""
    return float(np.mean(treated) / np.mean(control) - 1.0)


def _anova(values, groups):
    """One-way ANOVA pieces: the between and within mean squares, the corrected group size n0, the groups and the values."""
    values = np.asarray(values, dtype=float)
    labels, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse).astype(float)
    sums = np.bincount(inverse, weights=values)
    k, n = len(labels), len(values)
    grand = values.mean()
    means = sums / counts
    ss_between = float((counts * (means - grand) ** 2).sum())
    ss_within = float(((values - means[inverse]) ** 2).sum())
    msb, msw = ss_between / (k - 1), ss_within / (n - k)
    n0 = (n - (counts ** 2).sum() / n) / (k - 1)  # the average group size, corrected for unequal groups
    return msb, msw, n0, k, n


def icc_oneway(values, groups):
    """The intra-class correlation of `values` within `groups`, by one-way ANOVA (the design effect's input)."""
    msb, msw, n0, _, _ = _anova(values, groups)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def icc_interval(values, groups, alpha=0.05):
    """The exact F-based interval for the ICC of `icc_oneway`, as (low, high): the F ratio at each tail of its F distribution."""
    msb, msw, n0, k, n = _anova(values, groups)
    f = msb / msw
    f_upper = sps.f.isf(alpha / 2, k - 1, n - k)  # the critical value with alpha / 2 above it
    f_lower = sps.f.isf(1 - alpha / 2, k - 1, n - k)
    low = (f / f_upper - 1) / (n0 - 1 + f / f_upper)
    high = (f / f_lower - 1) / (n0 - 1 + f / f_lower)
    return float(low), float(high)


def cluster_power(n_clusters, sd, delta, icc, users_per_cluster, n_sims, rng, alpha=0.05):
    """Share of simulated cluster-randomised tests that are significant: half the clusters are treated, drawn at random.

    Each cluster's mean carries the between-cluster part of the ICC; the test is a t-test on the cluster means. Each
    simulated test draws new cluster means (an approximation: the cities' own levels are not fixed across tests).
    """
    half = n_clusters // 2
    between = np.sqrt(icc) * sd
    within = np.sqrt((1 - icc) * sd**2 / users_per_cluster)
    wins = 0
    for _ in range(n_sims):
        treated = np.zeros(n_clusters, dtype=bool)
        treated[rng.permutation(n_clusters)[:half]] = True
        means = between * rng.standard_normal(n_clusters) + within * rng.standard_normal(n_clusters) + delta * treated
        wins += sps.ttest_ind(means[treated], means[~treated]).pvalue < alpha
    return wins / n_sims


def switchback_schedule(n_cities, n_blocks, rng):
    """A balanced random switchback schedule: (cities, blocks) bool, half of each city's blocks treated, in random order."""
    schedule = np.zeros((n_cities, n_blocks), dtype=bool)
    for c in range(n_cities):
        schedule[c, rng.permutation(n_blocks)[: n_blocks // 2]] = True
    return schedule


def switchback_arms(schedule, city, multiplier):
    """The control arm and the switchback arm: orders multiplied by `multiplier` in each city's treated blocks.

    A block is a city's day, the simulator's time unit (plan 3.6 asked for four-hour blocks; see the summary).
    """
    def mult(days):
        on = schedule[city[:, None], np.asarray(days)[None, :]]
        return np.where(on, multiplier, 1.0)

    control = world.Arm("control", lambda days: np.ones((len(city), len(days))))
    return control, world.Arm("switchback", mult)


def block_values(tables, city, schedule, control, treated):
    """Each block's realised mean completed orders per user: the treated arm's where the block is treated, else control's.

    `tables` are the scenario's arm tables over the full population; the result is (cities, days).
    """
    realised = np.where(schedule[city], tables[treated].orders, tables[control].orders)
    out = np.zeros(schedule.shape)
    for c in range(schedule.shape[0]):
        out[c] = realised[city == c].mean(axis=0)
    return out


def column_relatives(values, labels, control, treated):
    """One relative estimate per column of a (users, columns) array: treated against control, by the labels."""
    return [relative(values[labels == control, k], values[labels == treated, k]) for k in range(values.shape[1])]


def truth_at_offsets(expected, days, first, offsets, control, treated):
    """One relative truth per offset: the expected per-user values of the two arms at each user's own offset."""
    return [truth_relative(at_offsets(expected[control], days, first, [k])[:, 0],
                           at_offsets(expected[treated], days, first, [k])[:, 0]) for k in offsets]


def print_effects(label, estimates, truths):
    """One line per offset: the estimate with its interval and n, beside the true effect (simulator)."""
    for k, (r, t) in enumerate(zip(estimates, truths)):
        print(f"{label} {k:>2}: {relative_text(r)}; true effect (simulator) {pct(t)}")


def minutes_by_hour(table, mask):
    """Delivery minutes per completed order in each hour of the user-day, over the rows in `mask`."""
    h = table.hour[mask].ravel()
    minutes = np.bincount(h, weights=table.minutes[mask].ravel(), minlength=24)
    count = np.bincount(h, weights=table.orders[mask].ravel(), minlength=24)
    return minutes / count


def minutes_per_order_at(table, mask, hour):
    """Each user-day's delivery minutes per order at `hour`, for the user-days in `mask` with an order (one value each)."""
    rows = mask[:, None] & (table.hour == hour) & (table.orders > 0)
    return (table.minutes / np.maximum(table.orders, 1))[rows]


def courier_backlog_minutes(orders, unit, capacity, carry, travel):
    """Minutes per order in each hour of a small courier-queue model, separate from the app's simulator.

    Work arrives as `orders` times `unit` (courier units per order) and a city clears `capacity` units an hour. Unserved
    work is kept at the share `carry` and waits into the next hour, so one block's load reaches the next block. An order
    waits 60 * backlog / capacity minutes on top of `travel`, using the backlog at the start of its hour.
    """
    backlog = np.zeros(orders.shape[0])
    minutes = np.zeros(orders.shape)
    for t in range(orders.shape[1]):
        minutes[:, t] = travel + 60.0 * backlog / capacity
        unserved = np.maximum(0.0, backlog + orders[:, t] * unit[:, t] - capacity)
        backlog = carry * unserved
    return minutes


def global_minutes_effect(orders, capacity, carry, travel, work):
    """The planted global effect: minutes per order with every hour treated minus every hour control, on the same orders."""
    ones = np.ones(orders.shape)
    treated = courier_backlog_minutes(orders, ones * work, capacity, carry, travel)
    control = courier_backlog_minutes(orders, ones, capacity, carry, travel)
    return float(np.sum(orders * (treated - control)) / orders.sum())


def block_means(minutes, orders, schedule, block, wash=0):
    """Each block's order-weighted mean minutes per order, as (treated blocks, control blocks, share of orders dropped).

    `schedule` is (cities, blocks) and `minutes`, `orders` are (cities, hours) with `block` hours per block. A wash-out of
    `wash` hours drops the first hours of each block whose arm differs from the block before it.
    """
    cities, blocks = schedule.shape
    hour = np.arange(orders.shape[1])
    switched = np.zeros(schedule.shape, dtype=bool)
    switched[:, 1:] = schedule[:, 1:] != schedule[:, :-1]
    drop = switched[:, hour // block] & ((hour % block) < wash)[None, :]
    kept_orders = np.where(drop, 0.0, orders).reshape(cities, blocks, block).sum(axis=2)
    kept_minutes = np.where(drop, 0.0, minutes * orders).reshape(cities, blocks, block).sum(axis=2)
    means = kept_minutes / kept_orders
    return means[schedule], means[~schedule], float(orders[drop].sum() / orders.sum())


def signed_minutes(x):
    """Minutes to one decimal with a sign, or none when the value rounds to zero (chapter 9's style)."""
    return "0.0" if round(x, 1) == 0 else f"{x:+.1f}"


def minutes_text(est):
    """One estimate in minutes with its 95% interval and the treated and control block counts, on one line."""
    return (f"{signed_minutes(est.diff)} min (95% interval [{signed_minutes(est.low)}, {signed_minutes(est.high)}]), "
            f"n = {est.n_b:,} treated and {est.n_a:,} control blocks")


def world_minutes_by_hour(name):
    """Expected delivery minutes per order in each hour, in the all-control and all-treated worlds: {world: (24,) array}.

    Each day's courier state comes from world._state_from_multipliers, with every user on one arm's multipliers. Hours
    are averaged over the test's days, weighted by each city's expected orders that day. Expected values, not a run.
    Truth only.
    """
    spec = world.EXPERIMENTS[name]
    days = np.arange(spec.days)
    full = world.make_users()
    arms = world._arms_for(name, full, days, np.zeros(world.N_USERS, dtype=np.int64))
    out = {}
    for label, arm in (("all control", arms[0]), ("all treated", arms[1])):
        mult = arm.mult(days)
        total = np.zeros(24)
        weight = 0.0
        for d in days:
            m = mult[:, d]
            state = world._state_from_multipliers(int(d), m)
            active = d >= 7 * full.signup_week  # the same expected orders that the courier state is built from
            city_orders = np.bincount(full.city, weights=full.rate * active * m, minlength=3)
            total += (city_orders[:, None] * state.minutes).sum(axis=0)
            weight += city_orders.sum()
        out[label] = total / weight
    return out


def _switchback_coef(values, schedule):
    """A fit of each block's mean on a treated indicator, one indicator per city and one per day after the first.

    Returns (treated coefficient, its standard error, residual df, control blocks' mean, treated blocks, control blocks).
    The city indicators hold the intercept; least squares with the pseudo-inverse covariance.
    """
    cities, days = schedule.shape
    city, day = np.repeat(np.arange(cities), days), np.tile(np.arange(days), cities)
    x = np.column_stack([schedule.ravel().astype(float), np.eye(cities)[city], np.eye(days)[day][:, 1:]])
    y = np.asarray(values, dtype=float).ravel()
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    df = len(y) - x.shape[1]
    se = float(np.sqrt(resid @ resid / df * np.linalg.pinv(x.T @ x)[0, 0]))
    return float(beta[0]), se, df, float(values[~schedule].mean()), int(schedule.sum()), int((~schedule).sum())


def switchback_fit(values, schedule):
    """The switchback's effect within city and day, as the record `relative` returns (control first, treated second).

    The estimate and its 95% t interval are the treated coefficient, each divided by the control blocks' mean, which
    is treated as fixed. `values` and `schedule` are (cities, days).
    """
    coef, se, df, base, n_treated, n_control = _switchback_coef(values, schedule)
    t = sps.t.ppf(0.975, df)
    p = 2 * sps.t.sf(abs(coef / se), df)
    return Relative(coef / base, (coef - t * se) / base, (coef + t * se) / base, float(p), n_control, n_treated)


def schedule_p(values, schedule, rng, n_redraws):
    """Two-sided randomisation p-value: the share of re-drawn schedules whose coefficient is at least as far from zero.

    The block values are held fixed and the schedule is re-drawn with the same cities and days, so the draws respect
    the design. The observed schedule counts as one draw (the +1 in numerator and denominator), as in stats.permutation_p.
    """
    observed = abs(_switchback_coef(values, schedule)[0])
    cities, days = schedule.shape
    count = 0
    for _ in range(n_redraws):
        count += abs(_switchback_coef(values, switchback_schedule(cities, days, rng))[0]) >= observed - 1e-12
    return (count + 1) / (n_redraws + 1)
