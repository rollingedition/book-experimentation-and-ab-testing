"""A switchback of delivery-discount, analysed as it was drawn: within city and day, with its p-value from re-drawing the schedule.

A block is one city's day, the simulator's time unit. The schedule is fixed before the data, so it prints no split
check. The courier loads follow the schedule, so the switchback's courier effects are in its own blocks. The estimate
and p lines carry the point.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import designs, stats, world

DAYS = 14
rng = world.stream("example/switchback")
schedule = designs.switchback_schedule(len(world.CITIES), DAYS, rng)
print(f"blocks per arm by schedule: treated {schedule.sum()}, control {(~schedule).sum()} "
      f"(city by day, {schedule.size} blocks)")

full = world.make_users()
control, switchback = designs.switchback_arms(schedule, full.city, multiplier=1.08)  # delivery-discount's direct effect
tables = world.simulate(full, np.arange(DAYS), (control, switchback),
                        world.Scenario(np.zeros(world.N_USERS, dtype=np.int64), (switchback,)))
values = designs.block_values(tables, full.city, schedule, "control", "switchback")

est = designs.switchback_fit(values, schedule)
redraws = 2_000
p = designs.schedule_p(values, schedule, rng, redraws)
print(f"switchback estimate (city and day fixed effects), orders per user: {designs.pct(est.rel)} "
      f"(95% interval [{designs.pct(est.low)}, {designs.pct(est.high)}]), n = {est.n_b:,} treated and {est.n_a:,} control blocks")
print(f"randomisation p ({redraws:,} re-drawn schedules): {designs.p_text(p)}")
print(f"true effect (simulator), global: {designs.pct(world.global_worlds()['relative'])}")
