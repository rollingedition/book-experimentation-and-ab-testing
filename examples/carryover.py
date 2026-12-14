"""A switchback of a courier change with and without a one-hour wash-out, on a small queue model.

The model is separate from the app's simulator, which has no courier backlog carried from one time block into the next.
Blocks are four hours; the wash-out drops the first hour of each block that follows a switch.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import designs, stats, world

CITIES, BLOCK, HOURS = 8, 4, 24 * 28
CAPACITY, CARRY, TRAVEL, WORK = 60.0, 0.5, 25.0, 0.8  # units an hour, share of backlog kept, minutes, treated work
rng = world.stream("example/carryover")
schedule = designs.switchback_schedule(CITIES, HOURS // BLOCK, rng)
orders = rng.poisson(57.0, size=(CITIES, HOURS)).astype(float)
treated_hour = np.repeat(schedule, BLOCK, axis=1)
minutes = designs.courier_backlog_minutes(orders, np.where(treated_hour, WORK, 1.0), CAPACITY, CARRY, TRAVEL)
truth = designs.global_minutes_effect(orders, CAPACITY, CARRY, TRAVEL, WORK)  # the same orders: common random numbers
print(f"true effect (queue model): {designs.signed_minutes(truth)} min")

biases = {}
for label, wash in [("no wash-out", 0), ("one-hour wash-out", 1)]:
    treated, control, dropped = designs.block_means(minutes, orders, schedule, BLOCK, wash)
    est = stats.difference(control, treated)
    biases[wash] = est.diff - truth
    print(f"switchback, {label}: {designs.minutes_text(est)}")
    print(f"bias, {label}: {designs.signed_minutes(biases[wash])} min")
    print(f"share of orders dropped, {label}: {dropped:.1%}")
assert abs(biases[1]) < abs(biases[0]), "the wash-out should shrink the carryover bias"
