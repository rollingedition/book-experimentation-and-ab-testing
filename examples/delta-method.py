"""Ratio metrics on free-delivery-threshold: the delta-method interval, checked against a percentile bootstrap.

Basket cents per order is a ratio of per-user sums. The delta method gives its interval, and a by-hand bootstrap over
users checks it at full size. scipy's percentile bootstrap checks the by-hand bootstrap on a 5,000-user subsample.
scipy's default BCa method would give a different interval, so the check uses the percentile method.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np
from scipy import stats as sps

from lib import assign, metrics, world

EXPERIMENT = "free-delivery-threshold"
ARMS = ("control", "treatment")
run = world.run_experiment(EXPERIMENT)
test = metrics.window(run.observed, run.days >= 0)  # the 14 test days; history days are dropped

# The split check first, as chapter 3 runs it: the two arms' user counts against the planned 50/50 shares.
counts = [int((np.asarray(test.arm) == arm).sum()) for arm in ARMS]
_, p_srm = assign.srm_chi_square(counts, [0.5, 0.5])
print(f"split check (SRM), p: {p_srm:.3f}, n = {sum(counts):,} users")
assert p_srm >= 0.001

num, den = metrics.metric_sums(test, metrics.METRICS["basket_cents_per_order"], ARMS)
est = metrics.ratio(num, den, ARMS)  # arm minus control, delta method
for arm in ARMS:
    print(f"{arm} basket cents per order (ratio): {round(num[arm].sum() / den[arm].sum()):,} cents, "
          f"n = {len(num[arm]):,} users")
print(f"difference, delta method: {est.diff:+.0f} cents per order")
print(f"difference, delta-method 95% interval: [{est.low:.0f}, {est.high:.0f}] cents per order, "
      f"n = {est.n_a:,} and {est.n_b:,} users")

# The by-hand bootstrap resamples each arm's users; the statistic is the difference of the two ratios.
pairs = [np.column_stack([num[arm], den[arm]]) for arm in ARMS]
low, high = metrics.bootstrap_ci(pairs, lambda c, t: t[:, 0] / t[:, 1] - c[:, 0] / c[:, 1],
                                 world.stream("example/delta-method"), n_resamples=2000)
print(f"difference, bootstrap 95% interval: [{low:.0f}, {high:.0f}] cents per order, 2,000 resamples")

truth = world.expected_difference(EXPERIMENT, "basket_cents_per_order")
print(f"true effect (simulator): {round(truth):+,d} cents per order")
assert est.low <= truth <= est.high  # the delta-method interval covers the simulator's true effect

# The check: 5,000 users per arm, the by-hand bootstrap beside scipy's paired percentile bootstrap, for one arm.
sub_rng = world.stream("example/delta-method/subsample")
for arm, pair in zip(ARMS, pairs):
    rows = np.sort(sub_rng.choice(len(pair), size=5_000, replace=False))
    hand = metrics.bootstrap_ci((pair[rows],), lambda s: s[:, 0] / s[:, 1],
                                world.stream("example/delta-method/hand"), n_resamples=2000)
    ci = sps.bootstrap((pair[rows, 0], pair[rows, 1]), lambda a, b, axis=-1: a.sum(axis=axis) / b.sum(axis=axis),
                       paired=True, vectorized=True, method="percentile",
                       rng=world.stream("example/delta-method/scipy"), n_resamples=2000).confidence_interval
    gap = max(abs(hand[0] - ci.low), abs(hand[1] - ci.high)) / (hand[1] - hand[0])
    print(f"{arm} ratio, hand bootstrap 95% interval: [{hand[0]:.0f}, {hand[1]:.0f}] cents, n = 5,000 users")
    print(f"{arm} ratio, scipy percentile 95% interval: [{ci.low:.0f}, {ci.high:.0f}] cents, n = 5,000 users")
    print(f"{arm} largest end gap as a share of the width: {gap:.3f}")
    assert gap < 0.1  # the ends agree to a tenth of the width, which is what the prose claims
