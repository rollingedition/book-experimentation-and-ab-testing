"""Twenty metrics read on one simulated test, uncorrected and corrected, over 500 resampled tests of that one run.

Two metrics have planted effects (+6% and +5%) and eighteen are null. The 500 tests resample each arm's users with
replacement from the one run (chapter 4's simulated-tests method at the full arm size); nothing is simulated again.
The point rests on the uncorrected share of resampled tests with a false win among the null metrics, and on the
corrected shares beside it.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import corrections as c, plans, world

RUNS = 500
METHODS = (("uncorrected", "none"), ("Bonferroni", "bonferroni"), ("Holm", "holm"), ("Benjamini-Hochberg", "bh"))

readout = c.twenty_metric_readout(world.stream("example/twenty-metrics"))
c.split_check(readout.labels, c.ARMS, c.SHARES)  # the split gate comes before any estimate
print(f"metrics read: {len(c.NAMES)}, planted: {len(c.PLANTED_NAMES)}")
null_count = len(c.NAMES) - len(c.PLANTED_NAMES)
print(f"false-win chance for {null_count} independent null tests at 5% (formula): {1 - 0.95 ** null_count:.1%}")

# The planted effects in the one run: relative to control's mean, with the interval and n, beside the truth.
estimates = dict(zip(c.NAMES, c.readout_estimates(readout)))
truths = plans.load_truth(c.EXPERIMENT)["truth"]
for name in c.PLANTED_NAMES:
    est = estimates[name]
    control_mean = readout.num[c.ARMS[0]][:, c.NAMES.index(name)].mean()  # every planted metric is a per-user mean
    relative = est.diff / control_mean
    # relative interval: the absolute interval over control's mean, its error ignored
    assert abs(truths[name]["relative"] - c.planted_truths()[name]) < 1e-12  # the plan's truth is the multiplier
    print(f"{name}, relative: {relative:+.1%} [{est.low / control_mean:+.1%}, {est.high / control_mean:+.1%}], "
          f"n {est.n_a:,} and {est.n_b:,}")
    print(f"true effect (simulator), {name}: {truths[name]['relative']:+.1%}")

# The same test read 500 times: which metrics are significant, uncorrected and after each correction.
p = c.resampled_p_values(readout, RUNS, world.stream("example/twenty-metrics/resamples"))
null = np.array([name not in c.PLANTED_NAMES for name in c.NAMES])
for label, method in METHODS:
    rejected = c.reject(p, method)
    print(c.share_line(f"{label}, false wins (any null metric) in {RUNS} tests", rejected[:, null].any(axis=1)))
    for name in c.PLANTED_NAMES:
        j = c.NAMES.index(name)
        print(c.share_line(f"{label}, true wins {name} in {RUNS} tests", rejected[:, j]))
