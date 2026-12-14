"""CUPAC: predict each user's orders in the next 28-day window from earlier features, and use the prediction as the
covariate.

The predictor is a least-squares fit from window A (days -56 to -29, orders included) to window B's orders (days -28 to
-1). Its coefficients are then applied to window B's features. No test-period data enters the fit.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import metrics, stats, variance, world

run = world.run_experiment("free-delivery-threshold")
test, pre = run.days >= 0, run.days < 0
users = run.population.users
# Window A, days -56 to -29. Before the test nobody has the change, so the simulator's untreated ('baseline') draws
# are what every user did.
earlier = world.simulate(users, np.arange(-56, -28))["baseline"]
window_b = metrics.window(run.observed, pre)

# The target is window B's orders over all 28 days, the same length as the features, so the fit maps one window to the
# next. The test is 14 days; theta in the adjustment absorbs the difference in scale.
target = window_b.orders.sum(axis=1).astype(float)
predictor = variance.cupac_fit(variance.cupac_features(earlier, users), target)  # fitted on window A only
share = variance.in_sample_share(target, predictor.predict(variance.cupac_features(earlier, users)))
print(f"history fit, share of the window-B orders explained (in sample): {share:.1%}")

arm = (run.labels == "treatment").astype(int)  # 0 for control, 1 for treatment
y = run.observed.orders[:, test].sum(axis=1).astype(float)  # orders over the 14 test days
x = run.observed.orders[:, pre].sum(axis=1).astype(float)  # CUPED's covariate: orders in the 28 days before the test
cupac_x = predictor.predict(variance.cupac_features(window_b, users))  # the fitted rule applied to window B's features
print(f"correlation of the CUPAC covariate with pre-test orders: {np.corrcoef(cupac_x, x)[0, 1]:.3f}")

raw = stats.difference(y[arm == 0], y[arm == 1])
results = {}
for label, covariate in (("CUPED", x), ("CUPAC", cupac_x)):
    theta = variance.cuped_theta(y, covariate, arm=arm)
    adjusted = variance.cuped_adjust(y, covariate, theta)
    results[label] = stats.difference(adjusted[arm == 0], adjusted[arm == 1])
    removed = 1 - results[label].se ** 2 / raw.se ** 2  # the share of the raw variance the covariate takes out
    print(f"{label}, share of variance removed: {removed:.1%}")
    print(f"{label}, users saved for the same precision: {len(y) * removed:,.0f} of {len(y):,}")

cupac = results["CUPAC"]
print(f"CUPAC-adjusted difference: {cupac.diff:+.3f} orders per user, interval [{cupac.low:.3f}, {cupac.high:.3f}], "
      f"n = {len(y):,}")
truth = world.expected_difference("free-delivery-threshold", "orders_per_user")
print(f"true effect (simulator): {truth:+.3f} orders per user")
