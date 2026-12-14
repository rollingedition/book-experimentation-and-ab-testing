"""tea-tasting's RatioOfMeans interval for orders per session on free-delivery-threshold, beside the delta-method one.

The two use the same per-user sums and the same delta-method variance, so their intervals should agree to rounding;
tea-tasting's default Student's t interval matches the book's normal one at this size.
The assertion checks that they agree to a millionth; the printed lines show four decimals. The simulator's true effect
on orders per session is printed beside the intervals, and the delta-method interval is asserted to contain it.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np
import pandas as pd
import tea_tasting as tt

from lib import metrics, world

ARMS = ("control", "treatment")
run = world.run_experiment("free-delivery-threshold")
test = metrics.window(run.observed, run.days >= 0)  # the 14 test days; history days are dropped

# One row per user: the arm and the user's orders and sessions over the test days.
frame = pd.DataFrame({
    "arm": np.asarray(test.arm),
    "orders": test.orders.sum(axis=1).astype(float),
    "sessions": test.sessions.sum(axis=1).astype(float),
})
experiment = tt.Experiment(orders_per_session=tt.RatioOfMeans("orders", "sessions"), variant="arm")
result = experiment.analyze(frame, control="control")["orders_per_session"]  # treatment minus control

num, den = metrics.metric_sums(test, metrics.METRICS["orders_per_session"], ARMS)
delta = metrics.ratio(num, den, ARMS)  # the same estimate by the book's delta-method code
print(f"tea-tasting RatioOfMeans difference: {result.effect_size:+.4f} orders per session")
print(f"tea-tasting RatioOfMeans 95% interval: [{result.effect_size_ci_lower:.4f}, "
      f"{result.effect_size_ci_upper:.4f}], n = {delta.n_a:,} and {delta.n_b:,} users")
print(f"delta method difference: {delta.diff:+.4f} orders per session")
print(f"delta method 95% interval: [{delta.low:.4f}, {delta.high:.4f}], n = {delta.n_a:,} and {delta.n_b:,} users")
truth = world.expected_difference("free-delivery-threshold", "orders_per_session")
print(f"true effect (simulator), orders per session: {truth:+.4f} orders per session")
assert delta.low <= truth <= delta.high  # the interval the two methods agree on covers the planted effect
gap = max(abs(result.effect_size_ci_lower - delta.low), abs(result.effect_size_ci_upper - delta.high))
print(f"largest gap between the interval ends: {gap:.6f} orders per session")
assert abs(result.effect_size - delta.diff) < 1e-6 and gap < 1e-6  # the two methods agree
