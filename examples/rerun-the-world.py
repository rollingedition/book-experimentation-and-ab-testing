"""Re-run the reorder-button test 1,000 times on the same users and see how far each estimate moves.

Each re-run deals the same population into two arms at random, so the 1,000 estimates show the sampling distribution
of the difference: its centre is the true effect, and its spread is the standard error that one run's interval is
built from. The figure is that distribution, with the true effect dashed. The point rests on the spread of the
estimates (SD) and the mean standard error, which the example asserts agree within 5%.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import stats, world
from lib.figures import ACCENT, INK, new_figure, save

RERUNS = 1_000

run = world.run_experiment("reorder-button")
test = run.days >= 0  # the 14 test days
# Each user's orders over the test under both arms: the potential outcomes the simulator fixed for this population.
control_all = run.tables["control"].orders[:, test].sum(axis=1)
treatment_all = run.tables["treatment"].orders[:, test].sum(axis=1)
n = len(control_all)

rng = world.stream("example/rerun-the-world")
estimates, ses = np.empty(RERUNS), np.empty(RERUNS)
for i in range(RERUNS):
    # Half the population, chosen at random, gets the treatment; the rest keep the control.
    treated = np.zeros(n, dtype=bool)
    treated[rng.permutation(n)[: n // 2]] = True
    est = stats.difference(control_all[~treated], treatment_all[treated])  # treatment minus control
    estimates[i], ses[i] = est.diff, est.se

# The planted truth: the model's expected difference over this population, never estimated from the re-runs.
true_diff = world.expected_difference("reorder-button", "orders_per_user")
spread = estimates.std(ddof=1)
print(f"re-runs: {RERUNS:,}")
print(f"n per arm: {n // 2:,}")
print(f"mean of the estimates: {estimates.mean():+.3f} orders per user")
print(f"spread of the estimates (SD): {spread:.3f} orders per user")
print(f"standard error, normal approximation (mean over re-runs): {ses.mean():.3f} orders per user")
print(f"true effect (simulator): {true_diff:+.3f} orders per user")
# One run's standard error predicts the spread of the re-runs to within a few per cent.
assert abs(ses.mean() - spread) / spread < 0.05

fig, ax = new_figure()
ax.hist(estimates, bins=40, color=ACCENT)
ax.axvline(true_diff, color=INK, linestyle="--", linewidth=1.2, label="true effect")
ax.legend()
ax.set_xlabel("treatment minus control, orders per user over 14 days")
ax.set_ylabel("re-runs")
save(fig, "sampling-distribution")
