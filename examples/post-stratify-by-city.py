"""Post-stratify the test by city: compare treatment and control inside each city, then average the city differences.

A city is fixed before the test, so the change cannot move it. Stratifying removes only the spread between the cities'
average orders. The share of variance it removes is the point, and CUPED's share on the same users is the comparison.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

from lib import stats, variance, world

run = world.run_experiment("free-delivery-threshold")
test = run.days >= 0
arm = (run.labels == "treatment").astype(int)  # 0 for control, 1 for treatment
y = run.observed.orders[:, test].sum(axis=1).astype(float)  # orders over the 14 test days
city = run.population.users.city  # fixed before the test, so the change cannot move it

raw = stats.difference(y[arm == 0], y[arm == 1])  # no stratum: the plain difference
strat = variance.stratified_difference(y, arm, city)
removed = 1 - strat.se ** 2 / raw.se ** 2  # the share of the raw variance that city takes out
print(f"unadjusted, diff: {raw.diff:+.3f} orders per user, interval [{raw.low:.3f}, {raw.high:.3f}], n = {len(y):,}")
print(f"post-stratified by city, diff: {strat.diff:+.3f} orders per user, "
      f"interval [{strat.low:.3f}, {strat.high:.3f}], n = {len(y):,}")
print(f"share of variance removed by city: {removed:.1%}")
truth = world.expected_difference("free-delivery-threshold", "orders_per_user")
print(f"true effect (simulator): {truth:+.3f} orders per user")
