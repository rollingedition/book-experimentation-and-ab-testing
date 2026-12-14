"""A covariate measured after assignment absorbs part of the effect it was meant to help with.

The first-three-days covariate is each user's orders on test days 0 to 2. Those days are part of the 14-day outcome, and
the treatment moves them, so adjusting for them removes part of the effect itself. The shift line is the point: it is
the change in the estimate from adding the covariate to the pre-test one.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import stats, variance, world

run = world.run_experiment("free-delivery-threshold")
test, pre = run.days >= 0, run.days < 0
first_three = (run.days >= 0) & (run.days < 3)  # test days 0 to 2, measured after assignment
arm = (run.labels == "treatment").astype(int)  # 0 for control, 1 for treatment
y = run.observed.orders[:, test].sum(axis=1).astype(float)  # orders over the 14 test days
early = run.observed.orders[:, first_three].sum(axis=1).astype(float)  # the first-three-days covariate
history = run.observed.orders[:, pre].sum(axis=1).astype(float)  # the pre-test covariate: no arm can move it

covariate = stats.difference(early[arm == 0], early[arm == 1])
print(f"first-three-days orders, treatment minus control: {covariate.diff:+.3f} orders per user, "
      f"interval [{covariate.low:.3f}, {covariate.high:.3f}], n = {len(y):,}")
unadjusted = stats.difference(y[arm == 0], y[arm == 1])  # no covariate: the plain difference
proper = variance.regression_adjust(y, arm, history)  # adjusted for pre-test orders
both = variance.regression_adjust(y, arm, np.column_stack([history, early]))  # adjusted for both covariates
for label, est in (("unadjusted", unadjusted), ("adjusted for pre-test orders", proper),
                   ("adjusted for pre-test and first-three-days orders", both)):
    print(f"{label}, diff: {est.diff:+.3f} orders per user, interval [{est.low:.3f}, {est.high:.3f}], n = {len(y):,}")
shift = both.diff - proper.diff
print(f"shift from adding the first-three-days covariate: {shift:+.3f} orders per user")
truth = world.expected_difference("free-delivery-threshold", "orders_per_user")
print(f"true effect (simulator): {truth:+.3f} orders per user")
# One run: this shows the direction of the bias, not its size.
assert shift < 0
