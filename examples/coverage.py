"""Re-run the reorder-button test 1,000 times and count how many 95% intervals contain the true effect.

Each re-run deals the users into two arms at random and builds Welch's 95% interval, as the chapter does by hand. If
the interval is built correctly, about 95 in 100 of them should cover the simulator's true effect; the rest miss it.
The point is the count of intervals covering the true effect.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np
from scipy import stats as sps

from lib import stats, world

RUNS = 1_000

run = world.run_experiment("reorder-button")
test = run.days >= 0  # the 14 test days
# Each user's orders over the test under both arms: the potential outcomes the simulator fixed for this population.
control_all = run.tables["control"].orders[:, test].sum(axis=1)
treatment_all = run.tables["treatment"].orders[:, test].sum(axis=1)
n = len(control_all)

rng = world.stream("example/coverage")
lows, highs = np.empty(RUNS), np.empty(RUNS)
for i in range(RUNS):
    # Half the population, chosen at random, gets the treatment; the rest keep the control.
    treated = np.zeros(n, dtype=bool)
    treated[rng.permutation(n)[: n // 2]] = True
    est = stats.welch(control_all[~treated], treatment_all[treated])  # Welch's interval, the one this chapter decides on
    lows[i], highs[i] = est.low, est.high

# The planted truth: the model's expected difference over this population.
true_diff = world.expected_difference("reorder-button", "orders_per_user")
covered = stats.coverage(lows, highs, true_diff)
count = int(round(covered * RUNS))
low, high = sps.binomtest(count, RUNS).proportion_ci(confidence_level=0.95, method="wilson")
print(f"intervals: {RUNS:,}")
print(f"n per arm: {n // 2:,}")
print(f"true effect (simulator): {true_diff:+.3f} orders per user")
print(f"intervals covering the true effect: {count:,}")
print(f"share covering the true effect: {covered:.1%} (95% interval [{low:.1%}, {high:.1%}])")
# A correct 95% interval covers the truth in about 95 of 100 re-runs: the Wilson interval for the share must contain 95%.
assert low <= 0.95 <= high
