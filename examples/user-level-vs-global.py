"""A user-level test of delivery-discount against the global effect of shipping it to everyone.

The discount's extra orders load the couriers, so delivery slows for everyone in the treated users' cities, and the
slower delivery cuts orders. The hour-12 lines carry the point: the two worlds differ, and the arms of one test can't.
Figure: delivery minutes per order by hour, for both worlds and both arms.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import designs, stats, world
from lib.figures import ACCENT, MUTED, new_figure, save

NAME = "delivery-discount"
PEAK = 12  # the hour profile's lunch peak (plan 3.3)
run = world.run_experiment(NAME)
control, treated = world.EXPERIMENTS[NAME].arms
designs.split_gate(run.labels, (control, treated), (0.5, 0.5))

obs = run.observed
orders = obs.orders.sum(axis=1).astype(float)  # per user, over the 14 test days
est = designs.relative(orders[run.labels == control], orders[run.labels == treated])
print(f"user-level estimate, orders per user: {designs.relative_text(est)}")

# Truth: the user-level population's expected means, and the all-treated and all-control worlds.
user_c, user_t = world.expected_means(NAME, "orders_per_user")
user_truth = user_t / user_c - 1
global_truth = world.global_worlds(NAME)["relative"]
print(f"true effect (simulator), user-level: {designs.pct(user_truth)}")
print(f"true effect (simulator), global: {designs.pct(global_truth)}")
print(f"user-level truth minus global truth: {100 * (user_truth - global_truth):+.1f} percentage points")

peak = stats.difference(designs.minutes_per_order_at(obs, run.labels == control, PEAK),
                        designs.minutes_per_order_at(obs, run.labels == treated, PEAK))
per_hour = {arm: designs.minutes_by_hour(obs, run.labels == arm) for arm in (control, treated)}
worlds = designs.world_minutes_by_hour(NAME)  # expected values, truth only
assert (worlds["all treated"] >= worlds["all control"]).all(), "the all-treated world should never be faster"
print(f"true delivery minutes per order at hour {PEAK} (simulator): all control {worlds['all control'][PEAK]:.1f} min, "
      f"all treated {worlds['all treated'][PEAK]:.1f} min, all treated minus all control {designs.signed_minutes(worlds['all treated'][PEAK] - worlds['all control'][PEAK])} min")
print(f"within-test gap at hour {PEAK}, treatment minus control: {designs.signed_minutes(peak.diff)} min "
      f"(95% interval [{designs.signed_minutes(peak.low)}, {designs.signed_minutes(peak.high)}]), "
      f"n = {peak.n_a:,} and {peak.n_b:,} user-days")

fig, ax = new_figure()
ax.plot(np.arange(24), worlds["all control"], color=MUTED, linestyle="--", label="all control (simulator)")
ax.plot(np.arange(24), worlds["all treated"], color=ACCENT, linestyle="--", label="all treated (simulator)")
ax.plot(np.arange(24), per_hour[control], color=MUTED, label="control in the test")
ax.plot(np.arange(24), per_hour[treated], color=ACCENT, label="treatment in the test")
ax.set_xlabel("hour of the user-day")
ax.set_ylabel("delivery minutes per order")
fig.legend(loc="outside upper center", ncol=2)
save(fig, "delivery-time-by-hour")
