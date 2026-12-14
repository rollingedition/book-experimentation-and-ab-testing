"""Among the simulated reorder-button tests that come out significant, how far the estimates overshoot the true effect
and how often they point the wrong way, at sizes below and at the planned size.

The tests are the ones power-by-simulation draws, from the same pool. Exaggeration (type M) is the mean significant
estimate over the true effect; a significant estimate with the wrong sign is a type S error.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np
from scipy import stats as sps

from lib import power, world

RUNS = 1_000
SIZES = (2_500, 5_000, 10_000, 25_000)  # users per arm; the last is the planned size
ALPHA = 0.05

run = world.run_experiment("reorder-button")
test = run.days >= 0  # the 14 test days
control_pool = run.tables["control"].orders[:, test].sum(axis=1).astype(float)
treatment_pool = run.tables["treatment"].orders[:, test].sum(axis=1).astype(float)

# The truth the estimates are measured against: the model's expected difference, which the planted +5% produces.
true_diff = world.expected_difference("reorder-button", "orders_per_user")
print(f"true effect (simulator): {true_diff:+.3f} orders per user")

rng = world.stream("example/underpowered-wins")
for n in SIZES:
    diffs, pvalues = power.simulated_tests(control_pool, treatment_pool, n, rng, RUNS, ALPHA)
    significant = pvalues < ALPHA
    kept = diffs[significant]
    k = len(kept)
    low, high = sps.binomtest(k, RUNS).proportion_ci(confidence_level=0.95, method="wilson")
    print(f"significant at {n:,} per arm, of {RUNS:,} tests: {k:,} ({k / RUNS:.1%} [{low:.1%}, {high:.1%}])")
    # The interval for the mean estimate is 1.96 standard errors either side, divided by the true effect.
    exaggeration = kept.mean() / true_diff
    half_width = 1.96 * kept.std(ddof=1) / np.sqrt(k) / true_diff
    print(f"mean exaggeration, significant tests at {n:,} per arm: {exaggeration:.2f}x "
          f"[{exaggeration - half_width:.2f}, {exaggeration + half_width:.2f}], n {k} significant")
    wrong_sign = int(np.count_nonzero(significant & (diffs < 0)))
    low, high = sps.binomtest(wrong_sign, k).proportion_ci(confidence_level=0.95, method="wilson")
    print(f"wrong sign among significant tests at {n:,} per arm: {wrong_sign:,} of {k} significant "
          f"({wrong_sign / k:.1%} [{low:.1%}, {high:.1%}])")
