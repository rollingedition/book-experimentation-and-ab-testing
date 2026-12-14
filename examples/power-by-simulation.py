"""The share of simulated reorder-button tests that come out significant at three sizes, against the power the formula
gives, with the free-delivery-threshold plan's size marked on the figure.

The simulator's outcomes for the reorder-button population are the pool each test draws from (power.simulated_tests
says how). The planted effect is +5%, so the share of significant tests is the power for that effect.
"""
import lib  # first: fixes threads and seeds before any numerical library loads
import numpy as np

from lib import plans, power, stats, world
from lib.figures import ACCENT, INK, MUTED, new_figure, save

RUNS = 1_000
SIZES = (20_000, 25_000, 40_000)  # users per arm
ALPHA = 0.05

control_pool, treatment_pool = power.experiment_pools("reorder-button")
sd = control_pool.std(ddof=1)  # the formula's SD: orders per user over 14 days, without the change, across all sampled users

truth_control, truth_treatment = world.expected_means("reorder-button", "orders_per_user")
true_diff = world.expected_difference("reorder-button", "orders_per_user")
true_rel = true_diff / truth_control
print(f"control orders per user, 14 days, SD: {sd:.3f}")
print(f"true effect (simulator): {true_diff:+.3f} orders per user")
print(f"true effect (simulator), relative: {true_rel:+.1%}")
# The planted relative effect (plan truth.toml) is +5%, and the model expectation agrees to a tenth of a point.
assert abs(true_rel - plans.load_truth("reorder-button")["truth"]["orders_per_user"]["relative"]) < 0.001

# The planned size is the free-delivery-threshold plan's: its population over two arms.
planned = plans.load_plan("free-delivery-threshold")["population_size"] // 2
assert planned in SIZES
print(f"planned size, free-delivery-threshold, users per arm: {planned:,}")

# One stream for all three sizes, so each size's draws follow the previous size's in a fixed order.
rng = world.stream("example/power-by-simulation")
shares = {}
for n in SIZES:
    significant = power.significant_tests(control_pool, treatment_pool, n, rng, RUNS, ALPHA)
    shares[n] = significant / RUNS
    # The 95% interval for a share, from the Wilson score method, which stays inside 0 and 1 at small counts.
    low, high = power.wilson_interval(significant, RUNS)
    print(f"significant at {n:,} per arm, share of {RUNS:,} simulated tests: {shares[n]:.1%} "
          f"[{low:.1%}, {high:.1%}], n {RUNS:,} tests")
    print(f"formula power at {n:,} per arm: {stats.power_means(true_diff, sd, n):.2f}")
    assert abs(shares[n] - stats.power_means(true_diff, sd, n)) < 0.05

print(*(f"formula power at {n:,} per arm: {stats.power_means(true_diff, sd, n):.2f}" for n in (5_000, 50_000)), sep="\n")

# The figure: the formula's power from 5,000 to 50,000 users per arm, the simulated shares, and the planned size.
users = np.arange(5_000, 50_001, 500)
fig, ax = new_figure()
ax.plot(users, [stats.power_means(true_diff, sd, n) for n in users], color=INK, label="formula")
ax.scatter(SIZES, [shares[n] for n in SIZES], color=ACCENT, zorder=3, label=f"simulated, {RUNS:,} tests")
ax.axvline(planned, color=MUTED, linestyle="--", linewidth=1)
ax.text(planned + 600, 0.06, f"planned: {planned:,}", color=MUTED)
ax.set(ylim=(0, 1), xlabel="users per arm", ylabel="power (share significant)")
ax.xaxis.set_major_formatter("{x:,.0f}")
ax.legend(loc="upper left")
save(fig, "power-against-users")
