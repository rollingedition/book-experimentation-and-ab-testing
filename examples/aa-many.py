"""Run 1,000 A/A tests on the same users: how often does a test with no change show p below 0.05?

Both arms of each test get the control experience, so every difference is noise. At a significance level of 0.05 about
one test in twenty should come out "significant" when nothing has changed. The share and its 95% interval are printed.
Each A/A test computes its p-value with chapter 1's normal approximation, which at this size matches Welch's to the
printed digit. The point is the count of tests with p below 0.05.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
from dataclasses import replace

import numpy as np
from scipy import stats as sps

from lib import metrics, stats, world

RUNS = 1_000
LEVEL = 0.05

run = world.run_experiment("aa-split")  # the A/A split from chapter 1: a population with no planted change
test = run.days >= 0  # the 14 test days
# Each user's orders over the test with no change: the control arm's potential outcome, for every user.
control_all = run.tables["control"].orders[:, test].sum(axis=1)
n = len(control_all)
half = n // 2

rng = world.stream("example/aa-many")
p_values = np.empty(RUNS)
for i in range(RUNS):
    # Each A/A test deals the users into two arms at random and compares them.
    order = rng.permutation(n)
    p_values[i] = stats.difference(control_all[order[:half]], control_all[order[half:]]).p

below = int(np.count_nonzero(p_values < LEVEL))
share = below / RUNS
# The 95% interval for a share, from the Wilson score method, which stays inside 0 and 1 at small counts.
low, high = sps.binomtest(below, RUNS).proportion_ci(confidence_level=0.95, method="wilson")
print(f"A/A tests: {RUNS:,}")
print(f"n per arm: {half:,}")
print(f"tests with p below {LEVEL:.2f}: {below:,}")
print(f"share with p below {LEVEL:.2f}: {share:.1%} (95% interval [{low:.1%}, {high:.1%}])")
# The level promises about one in twenty; 1,000 tests put a three-standard-error band around 50.
assert 30 <= below <= 70
