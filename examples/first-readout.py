"""Read the reorder-button test once, after two weeks: each arm's orders per user with its 95% interval, and the figure.

The figure and the printed lines come from the same estimates. Whether the interval for the difference includes
zero is printed as yes or no, and asserted, because the prose says which it is.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
from dataclasses import replace

import numpy as np
from scipy import stats as sps

from lib import metrics, stats, world
from lib.figures import ACCENT, INK, MUTED, new_figure, save

run = world.run_experiment("reorder-button")
test = run.days >= 0  # the 14 test days
# orders_per_user sums every day in the table it is given, so the history days are dropped first.
window = replace(run.observed, orders=run.observed.orders[:, test])
per_user = metrics.orders_per_user(window, ["control", "treatment"])
control, treatment = per_user["control"], per_user["treatment"]

z = sps.norm.ppf(0.975)  # the multiple that leaves 95% of the normal distribution in the middle, about 1.96
means, lows, highs = {}, {}, {}
for arm, values in (("control", control), ("treatment", treatment)):
    se = values.std(ddof=1) / np.sqrt(len(values))  # the standard error of one arm's mean
    means[arm] = values.mean()
    lows[arm], highs[arm] = values.mean() - z * se, values.mean() + z * se
    print(f"{arm} mean: {means[arm]:.3f}")
    print(f"{arm} 95% interval: [{lows[arm]:.3f}, {highs[arm]:.3f}]")
    print(f"{arm} n: {len(values):,}")

est = stats.difference(control, treatment)  # treatment minus control
print(f"difference: {est.diff:+.3f} orders per user")
print(f"difference 95% interval: [{est.low:.3f}, {est.high:.3f}]")
includes_zero = est.low <= 0 <= est.high
print(f"interval includes zero: {'yes' if includes_zero else 'no'}")
assert not includes_zero  # the interval excludes zero on this run; one run still does not settle the question

fig, ax = new_figure()
ax.errorbar([0], [means["control"]],
            yerr=[[means["control"] - lows["control"]], [highs["control"] - means["control"]]],
            fmt="o", color=INK, capsize=4, label="control")
ax.errorbar([1], [means["treatment"]],
            yerr=[[means["treatment"] - lows["treatment"]], [highs["treatment"] - means["treatment"]]],
            fmt="o", color=ACCENT, capsize=4, label="treatment")
# The control mean, dashed and muted, so the treatment's place against it is visible without colour alone.
ax.axhline(means["control"], color=MUTED, linestyle="--", linewidth=1)
ax.set_xticks([0, 1], ["control", "treatment"])
ax.set_xlim(-0.5, 1.5)
ax.set_ylabel("orders per user over 14 days")
save(fig, "orders-per-user-by-arm")
