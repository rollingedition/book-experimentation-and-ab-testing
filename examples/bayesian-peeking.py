"""Stopping an A/A test when the chance to beat control passes 95%: the false-win share, on the paths of peeking-aa.

With a flat prior the difference's posterior is Normal, so the chance to beat control is the normal CDF of the
z-statistic. The paths are the same as peeking-aa's (same stream, same covariance, same size), so the two rules read
the same data. The last line is the paired comparison of the two rules on those paths, the one the prose rests on.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np
from scipy.stats import binomtest

from lib import bayes, sequential as sq, world

RUNS, N = 2_000, 20_000  # the same tests as peeking-aa
Z = 1.959964

run = world.run_experiment("aa-split")  # the same covariance as peeking-aa
test = run.days >= 0
orders = run.observed.orders[:, test].astype(float)
cov, means = sq.cumulative_model(orders[run.labels == "control"], orders[run.labels == "treatment"])

z = sq.peek_aa(cov, N, RUNS, world.stream("example/peeking-aa"))  # identical to peeking-aa's paths
chance = bayes.chance_to_beat_normal(z)
chance_any, p_any = (chance >= 0.95).any(axis=1), (np.abs(z) >= Z).any(axis=1)
print("true effect (simulator), relative: +0.0%")
print(f"stopped at a chance of 95%, day 14 only: {sq.share_text(int((chance[:, -1] >= 0.95).sum()), RUNS)}")
print(f"stopped at a chance of 95%, any of 14 daily looks: {sq.share_text(int(chance_any.sum()), RUNS)}")
print(f"two-sided p < 0.05 at any of 14 daily looks, same paths: {sq.share_text(int(p_any.sum()), RUNS)}")
b, c = int((chance_any & ~p_any).sum()), int((p_any & ~chance_any).sum())
print(f"same paths, stopped by the chance rule only: {b:,} of {RUNS:,}")
print(f"same paths, stopped by the p-value rule only: {c:,} of {RUNS:,}")
print(f"paired test on the tests only one rule stops, p (exact binomial): {binomtest(b, b + c, 0.5).pvalue:.3f}")
