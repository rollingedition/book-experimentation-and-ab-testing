"""Adjust the test with CUPED: subtract the part of each user's outcome that their pre-test orders predict.

The covariate is orders in the 28 days before the test, which no arm can move. The share of variance removed is what
the users-saved line rests on, and the simulator's expected effect is printed last as the truth to compare with.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

from lib import stats, variance, world

run = world.run_experiment("free-delivery-threshold")
test, pre = run.days >= 0, run.days < 0
arm = (run.labels == "treatment").astype(int)  # 0 for control, 1 for treatment
y = run.observed.orders[:, test].sum(axis=1).astype(float)  # orders over the 14 test days
x = run.observed.orders[:, pre].sum(axis=1).astype(float)  # orders over the 28 days before the test

# Theta from both arms pooled, each centred on its own arm's mean, so the difference between arms can't enter it.
theta = variance.cuped_theta(y, x, arm=arm)
adjusted = variance.cuped_adjust(y, x, theta)
print(f"theta: {theta:.3f}")

raw = stats.difference(y[arm == 0], y[arm == 1])
cuped = stats.difference(adjusted[arm == 0], adjusted[arm == 1])
var_raw, var_adj = raw.se ** 2, cuped.se ** 2
removed = 1 - var_adj / var_raw  # the share of the raw variance the covariate takes out
print(f"variance of the raw difference: {var_raw:.6f}")
print(f"variance of the adjusted difference: {var_adj:.6f}")
print(f"share of variance removed: {removed:.1%}")
# The adjusted test needs (1 - removed) of the users for the same standard error, so this many users are saved.
print(f"users saved for the same precision: {len(y) * removed:,.0f} of {len(y):,}")
assert cuped.high - cuped.low < raw.high - raw.low  # the adjustment narrows the interval on this run

# The adjusted point moves by theta times this gap: the arms' pre-test orders differ by chance on this run.
gap = x[arm == 1].mean() - x[arm == 0].mean()
print(f"pre-test orders per user, treatment minus control: {gap:+.3f}")
print(f"unadjusted difference: {raw.diff:+.3f} orders per user, interval [{raw.low:.3f}, {raw.high:.3f}], "
      f"n = {len(y):,}")
print(f"CUPED-adjusted difference: {cuped.diff:+.3f} orders per user, interval [{cuped.low:.3f}, {cuped.high:.3f}], "
      f"n = {len(y):,}")
truth = world.expected_difference("free-delivery-threshold", "orders_per_user")
print(f"true effect (simulator): {truth:+.3f} orders per user")
