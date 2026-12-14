"""Users a 5% orders-per-user effect needs when users are randomised, and when whole cities are (3 cities).

The inputs come from 14 simulated days of reorder-button's population at baseline. The city design's inflation is the
design effect 1 + (m - 1) x ICC, with m the users in a city and ICC the share of variance that lies between cities.
The `cities per arm` lines and the two three-city power lines carry the point: a longer test makes each city bigger,
not more numerous.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

import numpy as np

from lib import designs, stats, world

WEEKLY_USERS = world.EXPERIMENTS["reorder-button"].population_size // 2  # 40,000 users in a fortnight, so 20,000 a week
SIMS = 2_000
users = world.population("reorder-button").users
orders = world.simulate(users, np.arange(14))["baseline"].orders.sum(axis=1).astype(float)
mean, sd = orders.mean(), orders.std(ddof=1)
delta = 0.05 * mean  # a 5% relative effect, as an absolute difference
print(f"orders per user over 14 days: mean {mean:.3f}, sd {sd:.3f}, n = {len(orders):,}")

icc = designs.icc_oneway(orders, users.city)
icc_low, icc_high = designs.icc_interval(orders, users.city)
m = len(orders) / 3  # the average city's users
design_effect = 1 + (m - 1) * icc
print(f"city ICC: {icc:.5f} (95% interval [{icc_low:.5f}, {icc_high:.5f}]), users per city: {m:,.0f}")
print(f"design effect: {design_effect:.1f} (from {1 + (m - 1) * icc_low:.1f} to {1 + (m - 1) * icc_high:.1f} "
      f"over the ICC's interval)")

user_n = stats.sample_size_means(delta, sd)  # per arm, randomised by user
city_n = user_n * design_effect  # per arm, randomised by city
print(f"user-randomised: {user_n:,.0f} users per arm, {2 * user_n:,.0f} in all, {2 * user_n / WEEKLY_USERS:.1f} weeks "
      f"at {WEEKLY_USERS:,} new users a week")
print(f"city-randomised: {city_n:,.0f} users per arm, so {city_n / m:.1f} cities per arm at {m:,.0f} users per city")
# The limit as a city grows: the design effect tends to m x ICC, so cities per arm tend to user_n x ICC.
print(f"cities per arm with unlimited users per city: {user_n * icc:.1f}")

# Three cities: each simulated test treats one city and leaves two, and tests the three city means. Users per city
# scale with the weeks; the per-user SD and the ICC are held at their 14-day values.
power = {}
for weeks in (2, 8):
    wins = designs.cluster_power(3, sd, delta, icc, weeks * WEEKLY_USERS / 3, SIMS, world.stream("example/cluster-power"))
    power[weeks] = wins
    print(f"city-randomised, 3 cities, {weeks} weeks: power {designs.share_text(round(wins * SIMS), SIMS)} "
          f"of simulated tests at a 5% effect")
assert city_n > user_n, "clustering by city needs more users than randomising by user"
assert power[8] < 0.8, "three cities stay underpowered at eight weeks"
