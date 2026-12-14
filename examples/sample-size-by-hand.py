"""The users a test needs for a 5% relative effect on orders per user, by formula for a mean and for a rate, checked
against statsmodels and tea-tasting, and what the reorder-button test detects at its planned size.

The planning SD and mean come from the 28-day pre-period, as the free-delivery-threshold plan says: its two 14-day
halves give one SD and one mean, measured before any test starts. The line the point rests on is
`means, users per arm, formula`, which the prose's 5% effect rests on.
"""
import lib  # first: fixes threads and seeds before any numerical library loads

from lib import plans, power, stats

# The test reads 14 days of orders, so the planning window is two 14-day halves of the pre-period, pooled.
pre = power.pre_period_orders()
halves = power.planning_halves(pre)
mean, sd = halves.mean(), halves.std(ddof=1)
delta = 0.05 * mean  # a 5% relative effect is 5% of the planning (pre-period) mean

print(f"pre-period, orders per user over 14 days, mean: {mean:.3f}")
print(f"pre-period, orders per user over 14 days, SD: {sd:.3f}")
print(f"effect to detect, orders per user: {delta:.3f}")

# The planning mean and SD, once per day of the week: day -28 is a Monday, so column 0 is Monday.
by_weekday = power.weekday_means(pre)
print(f"pre-period, busiest weekday, orders per user per day: {power.WEEKDAYS[by_weekday.argmax()]} {by_weekday.max():.3f}")
print(f"pre-period, quietest weekday, orders per user per day: {power.WEEKDAYS[by_weekday.argmin()]} {by_weekday.min():.3f}")
assert (-28) % 7 == (-14) % 7 == 0
print("planning halves and test start on a Monday: yes")

# The formula and statsmodels' NormalIndPower solve the same equation, so their n agree once rounded up.
n_formula = stats.sample_size_means(delta, sd)
n_statsmodels = power.statsmodels_sample_size(delta, sd)
print(f"means, users per arm, formula: {n_formula:,}")
print(f"means, users per arm, statsmodels: {n_statsmodels:,}")
assert n_formula == n_statsmodels

# A rate: the share of users with at least one order in a 14-day window, and its 5% relative effect.
p_control = (halves > 0).mean()
p_treat = 1.05 * p_control
print(f"rate, users ordering in 14 days, before the test: {p_control:.3f}")
print(f"rate, users per arm for a 5% relative effect: {power.sample_size_rates(p_control, p_treat):,}")

# The free-delivery-threshold plan: its population is the sized one, both arms together.
planned = plans.load_plan("free-delivery-threshold")["population_size"]
print(f"free-delivery-threshold, users needed for 5% at 80% power, both arms: {2 * n_formula:,}")
print(f"free-delivery-threshold, users planned, both arms: {planned:,}")
assert planned >= 2 * n_formula

# The reorder-button test has 40,000 users, 20,000 per arm, and is not sized by a plan: this is what it detects.
per_arm = 20_000
print(f"reorder-button, minimum detectable effect at 20,000 per arm, relative: {stats.mde_means(per_arm, sd) / mean:.1%}")
print(f"reorder-button, power for a 5% effect on the planning mean at 20,000 per arm: {stats.power_means(delta, sd, per_arm):.2f}")

# tea-tasting divides by the mean of the data it is given, so on the test's own users it returns a relative effect against the test's mean.
data = power.arm_data("free-delivery-threshold")
rel = power.tea_tasting_detectable(data)  # the detectable relative effect
print(f"tea-tasting, users in the data: {len(data):,}")
print(f"tea-tasting, relative effect detectable at 80% power: {rel:.1%}")
print(f"tea-tasting, test data (both arms), orders per user over 14 days, mean: {data.orders.mean():.3f}")
print(f"tea-tasting, test data (both arms), orders per user over 14 days, SD: {data.orders.std(ddof=1):.3f}")

# The pre-period halves, split into two arms of equal size, give the plan's own mean for the same users.
plan_rel = power.tea_tasting_detectable(power.halves_as_arms(halves), n_obs=50_000)
print(f"tea-tasting, relative effect detectable at 80% power, pre-period data at 50,000 users: {plan_rel:.1%}")
