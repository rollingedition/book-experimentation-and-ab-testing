"""Capping the basket cents of free-delivery-threshold's test days, with the cap set from the 28 days before the test.

Office accounts place orders with a heavy tail, so a few user-days hold baskets far larger than the rest. The cap is
the 99th percentile of the user-days with an order in the history, which no test value can move. The example prints
each arm's revenue per user with and without the cap, the width of the difference's interval both ways, and each
estimate's true effect under its own metric.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
from dataclasses import replace

import numpy as np

from lib import metrics, stats, world

ARMS = ("control", "treatment")
run = world.run_experiment("free-delivery-threshold")
test = metrics.window(run.observed, run.days >= 0)  # the 14 test days
history = run.observed.cents[:, run.days < 0]  # the 28 days before the test, before any exposure

# The cap comes from history only: the 99th percentile of user-days that had an order in the 28 days before.
threshold = metrics.cap_threshold(history[history > 0], q=0.99)
print(f"cap: {threshold:,} cents per user-day (99th percentile of history user-days with an order)")

office = run.population.users.is_office
print(f"office accounts: {int(office.sum()):,} users, n = {len(office):,} users in the population")
above = test.cents > threshold
print(f"user-days above the cap in the test: {int(above.sum()):,}, of which office accounts: "
      f"{int(above[office].sum()):,}")
assert 2 * above[office].sum() < above.sum()  # office accounts are a minority of the user-days above the cap

capped = replace(test, cents=metrics.cap(test.cents, threshold))  # the same table, each user-day capped
# The simulator runs both arms for every user under common random numbers, so each user's two potential outcomes
# are known. These are the realised average effects on these 50,000 users, not the model's expected values.
control_table, treated_table = (metrics.window(run.tables[arm], run.days >= 0) for arm in ARMS)
for label, table, cap_at in (("uncapped", test, None), ("capped", capped, threshold)):
    per_user = metrics.user_sums(table, "cents", ARMS)  # revenue per user over the test days
    est = stats.difference(per_user["control"], per_user["treatment"])
    for arm in ARMS:
        print(f"{label} {arm} revenue per user: {per_user[arm].mean():,.0f} cents, n = {len(per_user[arm]):,}")
    print(f"{label} difference: {est.diff:+,.0f} cents per user, 95% interval [{est.low:,.0f}, {est.high:,.0f}], "
          f"n = {est.n_a:,} and {est.n_b:,} users")
    truth = metrics.potential_difference(control_table, treated_table, cap_at).mean()
    print(f"{label} true effect on these users (simulator): {truth:+,.0f} cents per user")
    assert est.low <= truth <= est.high  # each interval covers its own metric's truth
    print(f"{label} interval width: {est.high - est.low:,.0f} cents per user")
    if label == "uncapped":
        width_uncapped = est.high - est.low
    else:
        width_capped = est.high - est.low
print(f"width of the capped interval as a share of the uncapped one: {width_capped / width_uncapped:.3f}")
assert width_capped < width_uncapped  # the cap is there to narrow the interval, and this run shows it does
