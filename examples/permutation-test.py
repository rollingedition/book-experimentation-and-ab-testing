"""The reorder-button p-value without a formula: shuffle the arm labels 5,000 times and count the gaps as large as the one seen.

If the arms made no difference, the labels would be arbitrary, so relabelling the users at random shows how big a gap
appears when the labels carry no information. The share of relabellings with a gap at least as large as the observed
one, in either direction, is the p-value. The Welch p-value and scipy's own permutation test are printed beside it.
The prose compares the two permutation p-values with the Welch one.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import math
from dataclasses import replace

import numpy as np
from scipy import stats as sps

from lib import metrics, stats, world


def p_text(p):
    """The p-value as the book prints it: three decimals, or "< 0.001" below that."""
    return f"{p:.3f}" if p >= 0.001 else "< 0.001"


RESAMPLES = 5_000
BATCH = 500  # relabellings held in memory at once; without a batch, scipy's resample matrix needs several gigabytes

run = world.run_experiment("reorder-button")
test = run.days >= 0  # the 14 test days
# orders_per_user sums every day in the table it is given, so the history days are dropped first.
window = replace(run.observed, orders=run.observed.orders[:, test])
per_user = metrics.orders_per_user(window, ["control", "treatment"])
control, treatment = per_user["control"], per_user["treatment"]

# Our own relabelling loop, in lib.stats: pool the users, shuffle the labels, count the gaps.
hand = stats.permutation_p(control, treatment, world.stream("example/permutation-test"), RESAMPLES, batch=BATCH)
# scipy's permutation test, with its own generator, so the two use different shuffles.
library = sps.permutation_test(
    (treatment, control),
    lambda x, y, axis: np.mean(x, axis=axis) - np.mean(y, axis=axis),
    vectorized=True,
    n_resamples=RESAMPLES,
    batch=BATCH,
    rng=world.stream("example/permutation-test/scipy"),
)
welch = stats.welch(control, treatment)

print(f"difference: {welch.diff:+.3f} orders per user")
print(f"Welch 95% interval: [{welch.low:.3f}, {welch.high:.3f}]")
print(f"relabellings: {RESAMPLES:,}")
print(f"permutation p-value (by hand): {p_text(hand)}")
print(f"scipy permutation p-value: {p_text(library.pvalue)}")
print(f"Welch p-value: {p_text(welch.p)}")
# Each p-value is a Monte Carlo estimate: the hand one is a share of RESAMPLES relabellings, and scipy's is twice a
# one-sided share. The gap between them has a standard error from both, and the assert allows four of them.
gap_se = math.sqrt(hand * (1 - hand) / RESAMPLES + 4 * (library.pvalue / 2) * (1 - library.pvalue / 2) / RESAMPLES)
print(f"Monte Carlo standard error of the gap: {gap_se:.3f}")
assert abs(hand - library.pvalue) < 4 * gap_se
# the hand estimate's own standard error is about a thousandth, so 0.01 allows for it and for the small gap between the
# permutation and Welch p-values
assert abs(hand - welch.p) < 0.01
